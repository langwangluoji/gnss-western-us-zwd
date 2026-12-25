"""Two support transformations of one latent Gaussian field. No target reader."""

from functools import lru_cache
import numpy as np
from scipy.special import ndtr, ndtri

METHODS = ("gaussian", "clipped", "lognormal")
BANDS = (50, 100, 150, 200)
DRY = 0.01
Z90 = ndtri(0.95)
SQRT_PI = np.sqrt(np.pi)


def phi(z):
    return np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)


def positive_parameters(m, s):
    m, s = np.broadcast_arrays(np.asarray(m, float), np.asarray(s, float))
    if not np.isfinite(m + s).all() or np.min(m) <= 0 or np.min(s) <= 0:
        raise ValueError("Strictly positive means and scales required")
    return m, s


def setup(m, s):
    """Population quantities. Compute changes around m to avoid cancellation."""
    m, s = positive_parameters(m, s)
    z = m / s
    p = ndtr(-z)
    density = phi(z)
    shift = s * density - m * p
    new_variance = s * s * ndtr(z) - m * s * density + m * m * p - shift * shift
    # Integral of F(t)^2 on t < 0. Antiderivative in standard units is
    # a*Phi(a)^2 + 2*Phi(a)*phi(a) - Phi(sqrt(2)*a)/sqrt(pi).
    reduction = s * (-z * p * p + 2 * p * density - ndtr(-np.sqrt(2) * z) / SQRT_PI)
    if (
        np.min(reduction) < -1.0e-13
        or np.min(shift) < -1.0e-13
        or np.min(new_variance) <= 0
    ):
        raise ArithmeticError("Non-physical moment")
    log_var = np.log1p((s / m) ** 2)
    return dict(
        below=p,
        shift=np.maximum(0, shift),
        variance=new_variance,
        gain=np.maximum(0, reduction),
        log_location=np.log(m) - log_var / 2,
        log_sd=np.sqrt(log_var),
    )


def intervals(m, s, cfg):
    """Central 90 percent endpoints of each law, including the mass at zero."""
    lo, hi = m - Z90 * s, m + Z90 * s
    a, b = cfg["log_location"], cfg["log_sd"]
    return dict(
        gaussian=(lo, hi),
        clipped=(np.maximum(0, lo), np.maximum(0, hi)),
        lognormal=(np.exp(a - Z90 * b), np.exp(a + Z90 * b)),
    )


def marginal(y, m, s):
    """Scoring for nonnegative observations. Missing entries allowed."""
    if np.any(y < 0) or np.isinf(y).any():
        raise ValueError("Expected nonnegative observations or missing values")
    m, s = positive_parameters(m, s)
    cfg = setup(m, s)
    location, scale = cfg["log_location"], cfg["log_sd"]
    z = (y - m) / s
    with np.errstate(divide="ignore"):
        q = (np.log(y) - location) / scale
    normal = s * (z * (2 * ndtr(z) - 1) + 2 * phi(z) - 1 / SQRT_PI)
    lognormal = y * (2 * ndtr(q) - 1) - 2 * m * (
        ndtr(q - scale) + ndtr(scale / np.sqrt(2)) - 1
    )
    crps = dict(gaussian=normal, clipped=normal - cfg["gain"], lognormal=lognormal)
    scores = {}
    for key, (lo, hi) in intervals(m, s, cfg).items():
        err = (m + cfg["shift"] if key == "clipped" else m) - y
        x = dict(
            crps=crps[key],
            cover90=((lo <= y) & (y <= hi)).astype(float),
            width90=hi - lo,
            bias=err,
            rmse=err * err,
        )
        for c in BANDS:
            prob = (
                ndtr((location - np.log(c)) / scale)
                if key == "lognormal"
                else ndtr((m - c) / s)
            )
            x["brier" + str(c)] = (prob - (y > c)) ** 2
        scores[key] = x
    for metric in ["cover90", *("brier" + str(c) for c in BANDS)]:
        np.testing.assert_array_equal(
            scores["clipped"][metric], scores["gaussian"][metric]
        )
    if any((x["crps"] < -1.0e-11).any() for x in scores.values()):
        raise ArithmeticError("Negative CRPS")
    return cfg["below"], scores


@lru_cache(maxsize=None)
def nodes(order):
    x, w = np.polynomial.legendre.leggauss(order)
    return (x + 1) / 2, w / 2


def clipped_cross(z1, z2, rho, order=24):
    """Covariance of (z1+X)+ and (z2+Y)+ for two unit Gaussian variates.

    Its derivative in rho is the probability that both arguments exceed zero.
    The next derivative is the bivariate density at (z1,z2). Integrate twice,
    substituting u=sin(theta) in the remainder at zero correlation.
    """
    z1, z2, rho = (np.asarray(t, float) for t in (z1, z2, rho))
    if np.any(np.abs(rho) > 1) or not np.isfinite(rho).all():
        raise ValueError("Invalid latent correlations")
    a = np.arcsin(rho)
    dif = ((z1 - z2) * 0.5) ** 2
    add = ((z1 + z2) * 0.5) ** 2
    acc = np.zeros(np.broadcast_shapes(np.shape(z1), np.shape(z2), np.shape(rho)))
    for x, w in zip(*nodes(order)):
        u = np.sin(x * a)
        acc += w * (rho - u) * np.exp(-dif / (1 - u) - add / (1 + u))
    return rho * ndtr(z1) * ndtr(z2) + a * acc / (2 * np.pi)


def cross(m1, s1, m2, s2, rho, order=24):
    """Return conditional covariance, Pearson correlation and semivariance."""
    rho = np.asarray(rho, float)
    first, second = setup(m1, s1), setup(m2, s2)
    m1, m2 = np.asarray(m1, float), np.asarray(m2, float)
    s1, s2 = np.asarray(s1, float), np.asarray(s2, float)
    c = s1 * s2 * clipped_cross(m1 / s1, m2 / s2, rho, order)
    ell = m1 * m2 * np.expm1(rho * first["log_sd"] * second["log_sd"])
    a, b = first["variance"], second["variance"]
    x, y = m1 + first["shift"], m2 + second["shift"]

    def values(cov, corr, increment):
        if np.any(np.abs(corr) > 1 + 1.0e-8) or np.min(increment) < -1.0e-8:
            raise ArithmeticError("Invalid pair moment")
        return dict(covariance=cov, correlation=corr, semivariance=increment * 0.5)

    g = (m1 - m2) ** 2 + s1**2 + s2**2
    return dict(
        gaussian=values(s1 * s2 * rho, rho, g - 2 * s1 * s2 * rho),
        clipped=values(c, c / np.sqrt(a * b), (x - y) ** 2 + a + b - 2 * c),
        lognormal=values(ell, ell / (s1 * s2), g - 2 * ell),
    )
