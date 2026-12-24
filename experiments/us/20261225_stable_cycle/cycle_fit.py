"""Separate regularized seasonal updates by frequency at reference-only pseudo-sites."""

from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from stable_design import F, REGIONS, YEAR, write, table, load, digest
from crossfit import data, year_size, YEARS, ARCHIVE

FOLDS = tuple(range(2021, YEAR + 1))
LABELS = ("mean", "first_two", "other")
CURVES = ("S", "T", "M")
PARAMETERS = F / "cycle_parameters.json"
PENALTY = 0.05


@lru_cache(10)
def basis(y):
    n = year_size(y)
    t = np.arange(n) * 2 * np.pi / n
    b = np.stack(
        [np.ones(n), np.cos(t), np.sin(t), np.cos(2 * t), np.sin(2 * t)], axis=-1
    )
    return b


def repeat(x, y):
    assert len(x) == 365
    if year_size(y) == 365:
        return np.asarray(x, dtype=float)
    return np.concatenate(
        [x[:59], (x[58:59].astype(float) + x[59:60]) / 2, x[59:]], axis=0
    )


def split(R, surfaces, y):
    f = np.stack([surfaces[k].astype(float) - R for k in CURVES], axis=-1)
    x = f.reshape(len(f), -1)
    b = basis(y)
    coef = np.linalg.solve(b.T @ b, b.T @ x)
    middle = (b[:, 1:] @ coef[1:]).reshape(f.shape)
    avg = np.broadcast_to(coef[:1], x.shape).reshape(f.shape)
    u = np.stack([avg, middle, f - avg - middle], axis=-2)
    np.testing.assert_allclose(u.sum(-2), f, atol=5.0e-12, rtol=0.0)
    return u


def components(surfaces, year, base):
    assert np.array_equal(base["stations"], surfaces["stations"])
    R = repeat(base["S"], year)
    return R, split(R, surfaces, year)


def corrected(R, updates, w):
    w = np.asarray(w)
    assert (
        w.shape in ((1, 3), (3, 3))
        and w.min() >= -1.0e-8
        and w.sum(1).max() <= 1.0000001
    )
    out = R + np.sum(updates * w, axis=(-2, -1))
    return np.maximum(4.0, out), int((out < 4).sum())


def calendar(y, hist, base, params, mode="separate"):
    R, u = components(hist, y, base)
    return corrected(R, u, np.asarray(params[mode]["weights"]))


def window_mean(v, mask, a, b):
    # Prefix sums along calendar day. Validity must be decided by pseudo-site observations.
    assert v.shape[:2] == mask.shape
    sel = mask.reshape((*mask.shape, *(1 for i in range(v.ndim - 2))))
    z = np.cumsum(np.where(sel, v, 0.0), axis=0, dtype=float)
    n = len(mask) - 90
    return z[b : b + n] - z[a - 1 : a - 1 + n]


def moments(y, hist, base):
    R, u = components(hist, y, base)
    truth = hist["obs"].astype(float)
    ok = np.isfinite(truth)
    n = window_mean(ok, ok, 31, 90)
    keep = n >= 48
    eligible = (keep.sum(0) >= 30) & (ok.sum(0) >= 180)
    keep = keep[:, eligible]
    counts = keep.sum(0)

    def mean_square_terms(x):
        value = window_mean(x, ok, 31, 90)[:, eligible]
        return np.where(
            keep[..., None], value / np.maximum(n[:, eligible, None], 1), 0.0
        )

    z = np.concatenate([u.reshape((*R.shape, 9)), (R - truth)[..., None]], axis=-1)
    u0 = mean_square_terms(z)
    gram = np.einsum("bsk,bsl->skl", u0, u0, optimize=True) / counts[:, None, None]
    assert len(gram) > 0 and np.isfinite(gram).all()
    return gram, hist["fold"][eligible], counts


def statistic(w, m):
    a = np.r_[np.broadcast_to(np.asarray(w).reshape(-1, 3), (3, 3)).ravel(), 1.0]
    v = m @ a
    r2 = v @ a
    assert r2.min() >= -1e-7
    return np.sqrt(np.maximum(r2, 0) + 1.0e-12), v[:, :-1]


def loss(w, m, p):
    radius, grad = statistic(w, m)
    h = w.reshape(-1, 3)
    delta = h - 0.25
    anchor = 0.75 - h.sum(1)
    reg = (np.sum(delta**2) + anchor @ anchor) / len(h)
    deriv = (p / radius) @ grad
    if len(h) == 1:
        deriv = deriv.reshape(3, 3).sum(0)
    reggrad = (2 / len(h)) * (delta - anchor[:, None])
    return p @ radius + PENALTY * reg, deriv + PENALTY * reggrad.ravel()


def probabilities(groups):
    w = np.concatenate([np.full(len(m), 1 / (len(m) * len(groups))) for m in groups])
    assert abs(w.sum() - 1) < 1e-12
    return np.concatenate(groups), w


def optimize(groups, coarse):
    m, p = probabilities(groups)
    k = 1 if coarse else 3
    a = np.kron(np.eye(k), np.ones((1, 3)))
    con = dict(type="ineq", fun=lambda w: 1.0 - a @ w, jac=lambda w: -a)
    res = minimize(
        loss,
        np.full(3 * k, 0.25),
        args=(m, p),
        jac=True,
        bounds=[(0, 1)] * (3 * k),
        constraints=con,
        method="SLSQP",
        options={"ftol": 1.0e-12, "maxiter": 1000},
    )
    assert res.success, res.message
    h = np.maximum(0.0, res.x.reshape(k, 3))
    h /= np.maximum(1, h.sum(1, keepdims=True))
    value, gradient = loss(h.ravel(), m, p)
    # Certificate from the linearization of a differentiable convex program.
    gap = gradient @ h.ravel() - np.minimum(0.0, gradient.reshape(k, 3).min(1)).sum()
    assert -1e-9 <= gap < 5.0e-5, gap
    return dict(
        weights=h.tolist(),
        anchor=(1.0 - h.sum(1)).tolist(),
        criterion=float(value),
        optimality_gap_mm=float(max(gap, 0.0)),
        iterations=int(res.nit),
    )


def precompute():
    train = {}
    summary = []
    for r in REGIONS:
        base = data(r, 2017, "train")
        for y in YEARS[1:]:
            h = data(r, y, "train")
            m, fold, n = moments(y, h, base)
            train[r, y] = (m, fold, n)
            summary.append(
                dict(
                    region=r,
                    year=y,
                    sites=len(n),
                    issues=int(sum(n)),
                    folds=len(set(fold)),
                )
            )
    return train, pd.DataFrame(summary)


def run():
    info = digest(ARCHIVE)
    moments_by_year, d = precompute()
    results = {}
    rows = []
    for year in FOLDS:
        pool = [v[0] for (r, y), v in moments_by_year.items() if y < year]
        params = {k: optimize(pool, k == "shared") for k in ("separate", "shared")}
        print(year, params["separate"]["weights"], flush=True)
        results[str(year)] = params
        if year >= YEAR:
            continue
        choices = {
            "S": [[1, 0, 0]],
            "T": [[0, 1, 0]],
            "M": [[0, 0, 1]],
            "R": [[0, 0, 0]],
            "intercept": [[1, 0, 0], [0, 0, 0], [0, 0, 0]],
            **{k: v["weights"] for k, v in params.items()},
        }
        for r in REGIONS:
            m, fold, n = moments_by_year[r, year]
            for k, b in choices.items():
                e = statistic(b, m)[0]
                for j in (-1, 0, 1, 2, 3):
                    use = fold == j if j >= 0 else fold >= 0
                    if not use.any():
                        continue
                    rows.append(
                        dict(
                            year=year,
                            region=r,
                            model=k,
                            fold=j,
                            sites=int(use.sum()),
                            cases=int(n[use].sum()),
                            rmse=e[use].mean(),
                        )
                    )
    out = pd.DataFrame(rows)
    assert info == digest(ARCHIVE)
    note = dict(
        source=info,
        script=digest(F / "cycle_fit.py"),
        plan=digest(F / "estimation.json"),
        components=list(LABELS),
        changes=list(CURVES),
        weights=results,
        support=table(F / "cycle_support.csv", d),
        forward_before_clipping=table(F / "cycle_forward.csv", out),
    )
    print(write(PARAMETERS, note))
    print(out[out.fold == -1].groupby("model").rmse.mean())


@lru_cache(8)
def parameters(y):
    d = load(PARAMETERS)
    assert d["source"] == digest(ARCHIVE) and d["script"] == digest(F / "cycle_fit.py")
    return d["weights"][str(y)]


if __name__ == "__main__":
    run()
