"""Late location and dispersion updates. No verification observations enter estimation."""

import numpy as np
from scipy.optimize import minimize
from scipy.linalg import solve

from archive_design import DOMAINS
from annual_surface import build
from reference_update import signals, weights, averages
from season import annual

LIMIT = np.log(1.5)
POINT = (
    "original",
    "scaled",
    "common",
    "within",
    "combined",
    "scaled_previous",
    "within_previous",
    "unit_original",
    "unit_scaled",
    "unit_within",
)
LAW = ("var_base", "var_current", "var_previous")
UNIT = ("original", "scaled", "within")


def descriptors(region, orig, n):
    base = np.eye(len(DOMAINS))[DOMAINS.index(region)]
    v = np.c_[np.broadcast_to(base, (len(orig), len(base))), annual(orig, 2)[:, 1:]]
    return np.broadcast_to(v[:, None, :], (len(orig), n, v.shape[-1]))


def inputs(s, z, q, region, displaced=False):
    shift = 365 if displaced else 0
    mean = signals(z, s, q, shift)["adaptive"]
    raw = z[s.cut - shift : len(z) - shift, s.ok]
    x = (
        np.clip((raw - s.mean_ref[: len(raw)]) / s.sd_ref[: len(raw)], -4.0, 4.0) ** 2
        - 1.0
    )
    region_w = np.ones((1, x.shape[1])) / x.shape[1]
    idx = s.orig - s.cut
    common = averages(x, region_w)[idx]
    common = np.broadcast_to(common, (len(idx), len(q), 3))
    contrast = averages(x, weights(s.ref, q))[idx] - common
    variance = np.concatenate([mean, common, contrast], -1)
    calendar = descriptors(region, s.orig, len(q))
    return mean, variance, calendar


def precompute(z, r, q, o, cut, region, check=None):
    s = build(z[:cut], r, q, o, cut)
    if check is not None:
        np.testing.assert_allclose(s.stack(), check, atol=2.0e-5)
    return inputs(s, z, q, region)


def weight(mask):
    n = mask.sum(0)
    assert np.max(n) > 0
    w = mask / np.maximum(n, 1) / (n > 0).sum()
    assert abs(w.sum() - 1.0) < 1.0e-8
    return w


def deviations(x, mask, fold):
    u = np.zeros_like(x, dtype=float)
    keep = np.zeros_like(mask)
    for k in np.unique(fold):
        cols = fold == k
        b = mask[:, cols]
        valid = b.sum(1) >= 2
        m = (
            np.where(b[..., None], x[:, cols], 0.0).sum(1)
            / np.maximum(1, b.sum(1))[:, None]
        )
        u[:, cols] = x[:, cols] - m[:, None, :]
        keep[:, cols] = b & valid[:, None]
    return u, keep


def rms(x, w):
    return np.maximum(np.sqrt(w @ (x * x)), 1.0e-7)


def ridge(x, y, w):
    scale = rms(x, w)
    z = x / scale
    t = z.T * w
    coef = solve(t @ z + np.eye(z.shape[1]), t @ y, assume_a="pos") / scale
    return coef


def fit_log(x, offset, y, w, penalty):
    """Convex Gaussian loss on normalized squared errors with a fixed offset."""
    assert np.isfinite(x).all() and np.isfinite(y).all() and np.isclose(w.sum(), 1.0)

    def fun(a):
        v = x @ a + offset
        energy = y**2 * np.exp(-v)
        return float(0.5 * (w @ (v + energy) + (a * penalty) @ a)), 0.5 * x.T @ (
            w * (1.0 - energy)
        ) + penalty * a

    out = minimize(
        fun,
        np.zeros(x.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options=dict(ftol=1.0e-13, gtol=1.0e-9, maxiter=300),
    )
    assert out.success or np.max(abs(out.jac)) < 5.0e-6, out.message
    return out.x


def fit_variance(f, features, y, w):
    pen = np.r_[np.full(len(DOMAINS), 1.0e-6), np.full(4, 0.05)]
    a = fit_log(f, 0.0, y, w, pen)
    xw = f.T * w
    b = solve(xw @ f + 1.0e-8 * np.eye(f.shape[1]), xw @ features, assume_a="pos")
    z = features - f @ b
    scale = rms(z, w)
    c = fit_log(z / scale, f @ a, y, w, 1.0) / scale
    return {"base": a.tolist(), "project": b.tolist(), "effect": c.tolist()}


def estimate_mean(x, model):
    common = x[..., :3] @ np.asarray(model["common"])
    within = x[..., 3:] @ np.asarray(model["within"])
    scaled = x @ np.asarray(model["scaled"])
    original = x @ np.asarray(model["original"])
    return dict(
        original=original,
        scaled=scaled,
        common=common,
        within=within,
        combined=common + within,
    )


def estimate_sd(f, v, params):
    a, b, c = [np.asarray(params[k]) for k in ("base", "project", "effect")]
    base = np.exp(0.5 * (f @ a))
    multiplier = np.exp(np.clip(0.5 * ((v - f @ b) @ c), -LIMIT, LIMIT))
    return base, base * multiplier


def update(live, past, params):
    x, v, f = live
    other, contrast, g = past
    np.testing.assert_array_equal(f, g)
    a = estimate_mean(x, params)
    b = estimate_mean(other, params)
    for name in ("scaled", "within"):
        a[name + "_previous"] = b[name]
    for name in UNIT:
        a["unit_" + name] = a[name] / params["rms"][name]
    a["var_base"], a["var_current"] = estimate_sd(f, v, params["variance"])
    a["var_previous"] = estimate_sd(g, contrast, params["variance"])[1]
    assert tuple(a) == (*POINT, *LAW) and all(np.isfinite(t).all() for t in a.values())
    return a
