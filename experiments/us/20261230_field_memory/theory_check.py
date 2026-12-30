"""Verify bounded storage and four-cell risks without training or reading samples.

All continuous examples use population Gaussian laws. The program reads only
its published CSVs on verification. --write explicitly regenerates them.
"""
import argparse
import csv
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import expit, ndtr, ndtri, roots_hermitenorm, roots_legendre


DEST = Path(__file__).resolve().parent / "theory"
SQRT2PI = np.sqrt(2 * np.pi)

# A is at (0,0,-lag). Positions are relative to A, in km.
CASES = {
    "east": dict(b=(18, 0), y=(-18, 0)),
    "west": dict(b=(54, 0), y=(18, 0)),
    "middle": dict(b=(18, 0), y=(9, 0)),
    "both_positive": dict(b=(24, 0), y=(-24, 0)),
    "long_scale": dict(b=(18, 0), y=(-18, 0), length=85),
    "older": dict(b=(95, 0), y=(-105, 0), length=85, lag=5),
    "perpendicular": dict(b=(0, 18), y=(-18, 0)),
    "contrast": dict(b=(18, 18), y=(18, -18), contrast=True),
    "contrast_static": dict(b=(18, 18), y=(18, -18), contrast=True, speed=0),
}


def pair_cov(b, y, length=20, lag=1, contrast=False, speed=18):
    """Return the two conditional covariance matrices of (A, B, Y).

    The instantaneous contrast is (X(y) - X(-y))/sqrt(2). Only A and B
    carry independent measurement errors. Each matrix is in squared mm.
    """
    if length <= 0 or lag <= 0:
        raise ValueError("require positive length and lag")
    loc = np.array([[0, 0, -lag], [*b, 0], [*y, 0], [-y[0], -y[1], 0]], float)
    projection = np.eye(4)[:3]
    if contrast:
        projection[2, 2:] = np.array([1, -1]) / np.sqrt(2)
    dt = loc[:, 2, None] - loc[:, 2]
    matrices = []
    for v in (speed, -speed):
        xy = loc[:, :2] - loc[:, 2:] * [v, 0]
        r = np.linalg.norm(xy[:, None] - xy, axis=-1) * np.sqrt(3) / length
        field = 400 * (1 + r) * np.exp(-r - abs(dt) / 12)
        k = projection @ field @ projection.T + np.diag([9, 9, 0])
        matrices.append((k + k.T) / 2)
    return np.array(matrices)


def _standardize(k):
    """Standardize observations only. Their marginal laws must not reveal sign."""
    k = np.asarray(k, float)
    if k.shape != (2, 3, 3) or not np.all(np.isfinite(k)):
        raise ValueError("two finite 3 by 3 covariances required")
    if not np.allclose(k, k.transpose(0, 2, 1)) or np.linalg.eigvalsh(k).min() <= 0:
        raise ValueError("positive definite symmetric matrices required")
    var = k.diagonal(axis1=1, axis2=2)[:, :2]
    if not np.allclose(var[0], var[1], atol=1e-12, rtol=1e-13):
        raise ValueError("single observations must have sign-independent marginals")
    scale = np.sqrt(np.r_[var[0], 1.0])
    return k / np.outer(scale, scale)


@lru_cache(maxsize=12)
def _nodes(n, hermite):
    if hermite:
        x, w = roots_hermitenorm(n)
        return x, w / SQRT2PI
    x, w = roots_legendre(n)
    return 10 * x, 10 * w


def _mixture_gain(k, degree):
    """Hermite integral of the squared departure from the best linear read."""
    c, h = k[:, :2, :2], k[:, :2, 2]
    linear = np.linalg.solve(c.mean(0), h.mean(0))
    beta = np.linalg.solve(c, h[:, :, None])[:, :, 0]
    inv = np.linalg.inv(c)
    det = np.linalg.slogdet(c)[1]
    nodes, weights = _nodes(degree, True)
    z = np.stack(np.meshgrid(nodes, nodes), axis=-1).reshape(-1, 2)
    gain = 0.0
    for cov in c:
        x = z @ np.linalg.cholesky(cov).T
        odds = det[1] - det[0] + ((x @ (inv[1] - inv[0])) * x).sum(1)
        excess = x @ (beta[1] - linear) + expit(odds / 2) * (x @ (beta[0] - beta[1]))
        gain += 0.5 * (weights @ np.square(excess).reshape(degree, degree) @ weights)
    return gain


def _direct_risk(k, degree):
    """Independent Cartesian Legendre integral of posterior variance."""
    z, w = _nodes(degree, False)
    a, b = z[:, None], z[None, :]
    joint = []
    for mat in k:
        rho, u, v = mat[0, 1], mat[0, 2], mat[1, 2]
        var = 1 - rho**2
        density = np.exp(-0.5 * (b**2 + (a - rho * b)**2 / var))
        mu = v * b + (u - rho * v) * (a - rho * b) / var
        noise = mat[2, 2] - v**2 - (u - rho * v)**2 / var
        joint.append((density / (4 * np.pi * np.sqrt(var)), mu, noise))
    (p, m, s), (q, n, t) = joint
    density = p + q
    if abs(w @ density @ w - 1) > 1e-9:
        raise ArithmeticError("check the integration domain and resolution")
    mix = np.divide(p, density, out=np.zeros_like(p), where=density > 0)
    return w @ (p * s + q * t + q * mix * (m - n)**2) @ w


def _cubic_gain(k):
    """Exact projection on A^3, A^2 B, A B^2, B^3 after removing linear terms."""
    rho, u, v = k[:, 0, 1], k[:, 0, 2], k[:, 1, 2]
    r, t, d = [np.mean(rho**i) for i in (1, 2, 3)]
    fourth = np.array([[3, 3*r], [3*r, 1+2*t], [1+2*t, 3*r], [3*r, 3]])
    sixth = np.array([15, 15*r, 3+12*t, 9*r+6*d, 3+12*t, 15*r, 15])
    powers = np.arange(4)
    gram = sixth[powers[:, None] + powers]
    cross = np.mean([3*u, 2*rho*u+v, u+2*rho*v, 3*v], axis=1)
    piv = np.linalg.solve(k.mean(0)[:2, :2], fourth.T).T
    h = cross - piv @ k.mean(0)[:2, 2]
    return h @ np.linalg.solve(gram - piv @ fourth.T, h)


def four_cells(covariances, degree=384):
    """Bayes risks M and G share the first three cells. Order is A then B."""
    k = _standardize(covariances)
    mean = k.mean(0)
    c = mean[:2, :2]
    h = mean[:2, 2]
    r00 = mean[2, 2]
    r10, r01 = r00 - h*h
    r11g = r00 - h @ np.linalg.solve(c, h)
    gain = _mixture_gain(k, degree)
    r11m = r11g - gain
    jg = r10 - r11g - r00 + r01
    oracle = np.mean([m[2, 2] - m[:2, 2] @ np.linalg.solve(m[:2, :2], m[:2, 2])
                      for m in k])
    return dict(R00=r00, R10=r10, R01=r01, R11_M=r11m, R11_G=r11g,
                J_M=jg+gain, J_G=jg, nonlinear_gain=gain,
                J_M_cubic_lower=jg+_cubic_gain(k), J_M_oracle_upper=jg+r11g-oracle,
                direct_check_abs=abs(r11m - _direct_risk(k, 224)))


def quantized_risk(covariances, bits, gaussian=False, *, with_b=True, hermite=True):
    """Exact bin conditioning plus a 1D integral if B is observed.

    The bins are determined at encoding by the marginal distribution of A.
    No posterior, future availability or true sign enters the encoder.
    """
    if not isinstance(bits, int) or not 0 <= bits <= 10:
        raise ValueError("use 0..10 integer bits for this finite-bin check")
    k = _standardize(covariances)
    edges = ndtri(np.linspace(0, 1, 2**bits + 1))
    if gaussian:
        k = k.mean(0, keepdims=True)
    if not with_b:
        moment = -np.diff(np.exp(-edges**2 / 2)) / SQRT2PI
        return k[:, 2, 2].mean() - k[:, 0, 2].mean()**2 * 2**bits * (moment @ moment)
    z, w = _nodes(576, hermite)
    if not hermite:
        w = w * np.exp(-z*z/2) / SQRT2PI
    b = z[:, None]
    mass, first = 0.0, 0.0
    for mat in k:
        rho, u, v = mat[0, 1], mat[0, 2], mat[1, 2]
        sd = np.sqrt(1-rho*rho)
        t = (edges - rho * b) / sd
        lo, hi = t[:, :-1], t[:, 1:]
        p = np.where(lo >= 0, ndtr(-lo)-ndtr(-hi), ndtr(hi)-ndtr(lo))
        moment = -np.diff(np.exp(-t*t/2)) / SQRT2PI
        mass += p / len(k)
        first += (v*b*p + (u-rho*v)*moment/sd) / len(k)
    explained = np.divide(first*first, mass, out=np.zeros_like(first), where=mass > 1e-280)
    return k[:, 2, 2].mean() - w @ explained.sum(1)


def bit_frontier(n=3):
    """Exhaust the partitions of all 2^n sign strings, ignoring label permutations."""
    if n not in (1, 2, 3):
        raise ValueError("enumeration restricted to n=1,2,3")
    vectors = np.array(list(product((-1, 1), repeat=n)))
    count = len(vectors)
    best = np.full(count+1, np.inf)
    labels = np.zeros(count, dtype=int)
    visited = 0

    def visit(i, groups):
        nonlocal visited
        if i < count:
            for label in range(groups+1):
                labels[i] = label
                visit(i+1, max(groups, label+1))
            return
        visited += 1
        sums = np.zeros((groups, n))
        np.add.at(sums, labels, vectors)
        estimates = sums / np.bincount(labels)[:, None]
        loss = np.mean((vectors-estimates[labels])**2)
        best[groups] = min(best[groups], loss)

    visit(1, 1)
    out = []
    for b in range(n+1):
        states = 2**b
        bound = max(0., 1-(states-1)/n, 2*(1-states/count)/n)
        out.append(dict(n=n, bits=b, states=states, partitions=visited,
                        risk_lower=bound, best_mse=min(best[1:states+1]),
                        keep_coordinates_mse=1-b/n))
    return out


def tables():
    rows, bins = [], []
    for name, args in CASES.items():
        cov = pair_cov(**args)
        z = four_cells(cov)
        if not (z["direct_check_abs"] < 1e-7 and
                z["J_M_cubic_lower"] - 1e-9 <= z["J_M"] <= z["J_M_oracle_upper"] + 1e-9):
            raise ArithmeticError(name)
        rows.append(dict(case=name, **z))
        if name not in ("east", "west", "contrast"):
            continue
        for law in ("M", "G"):
            for bits in range(6):
                args_q = (cov, bits, law == "G")
                risk = quantized_risk(*args_q)
                check = quantized_risk(*args_q, hermite=False)
                before = quantized_risk(*args_q, with_b=False)
                full = z["R11_" + law]
                if abs(risk-check) > 1e-8 or risk < full-1e-9:
                    raise ArithmeticError((name, law, bits))
                row = dict(case=name, law=law, bits=bits, no_B=before, with_B=risk,
                           excess=risk-full, J_bits=before-risk-z["R00"]+z["R01"],
                           check_abs=abs(risk-check))
                row["G_excess_lower"] = (z["R01"]-full)*4.**(-bits) if law == "G" else ""
                bins.append(row)
    return {"four_cells.csv": rows, "quantized.csv": bins, "finite_states.csv": bit_frontier()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate theory/*.csv")
    options = parser.parse_args()
    data = tables()
    for name, records in data.items():
        path = DEST / name
        if options.write:
            DEST.mkdir(exist_ok=True)
            with path.open("w", encoding="utf8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
                writer.writeheader()
                for rec in records:
                    writer.writerow({k: format(v, ".12g") if isinstance(v, float) else v
                                     for k, v in rec.items()})
        with path.open(encoding="utf8", newline="") as f:
            for row, expected in zip(csv.DictReader(f), records, strict=True):
                if row.keys() != expected.keys():
                    raise ValueError(path)
                for key, val in expected.items():
                    if isinstance(val, str):
                        if row[key] != val:
                            raise ValueError((path, key, row[key], val))
                    else:
                        np.testing.assert_allclose(float(row[key]), val, rtol=1e-10, atol=1e-9)
        print(f"Verified {len(records)} rows in theory/{name}")


if __name__ == "__main__":
    main()
