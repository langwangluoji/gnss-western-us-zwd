"""Learn a sparse Gaussian adjustment by exact projection of a richer forecast.

At one scalar the two atoms M-S and M+S integrate every quadratic exactly.
For efficiency accumulate the quadratic/linear part as a small Gram matrix.
The log scale term is evaluated at every individual basis row.
"""

from time import monotonic
import numpy as np
import pandas as pd
from scipy.optimize import minimize

import distill_references as dr
import margin_cal as cal
from domain import HERE, digest, read, table, dump

FIT = HERE / "distillation_fit.json"
DEV = HERE / "distillation_development.csv"
METHODS = (
    "soft_global",
    "soft_scale",
    "soft",
    "teacher_mean",
    "original",
    "dense_fit",
    "supervised",
    "soft_matched",
)
NEW = tuple(k for k in METHODS if k not in ("original", "dense_fit"))
P = cal.PENALTY


def moments(m, s, teacher, teacher_s):
    if (
        s.min() <= 0
        or teacher_s.min() < 0
        or not np.isfinite(m + s + teacher + teacher_s).all()
    ):
        raise ValueError("Invalid sparse or rich parameters")
    return (teacher - m) / s, teacher_s / s


def gram(B, z, r, shift):
    """Expected second moment of [Bx * Z, -Bx], averaging rows and teachers."""
    if B.ndim != 2 or z.shape != r.shape or z.shape != (len(B),):
        raise ValueError("Incompatible forecast dimensions")
    if np.min(r) < 0 or not np.isfinite(z + r).all():
        raise ValueError("Teacher residuals")
    aa = B.T @ ((z * z + r * r)[:, None] * B)
    if shift:
        ab = -(B.T @ (z[:, None] * B))
        H = np.block([[aa, ab], [ab.T, B.T @ B]])
    else:
        H = aa
    H = 0.5 * (H + H.T) / len(B)
    assert np.linalg.eigvalsh(H).min() > -1e-9
    return H


def objective(x, B, H, ridge=P):
    d = B.shape[1]
    assert len(x) == len(H) and len(x) in (d, 2 * d)
    a = B @ x[:d]
    if a.min() <= 0:
        raise ValueError("Positive inverse scales required")
    delta = x.copy()
    delta[:d] -= 1
    grad = H @ x
    val = 0.5 * x @ grad - np.log(a).mean() + ridge * (delta @ delta) / d
    grad[:d] -= (1 / a) @ B / len(B)
    return val, grad + (2 * ridge / d) * delta


def fit(B, z, r, shift=True, ridge=P):
    d = B.shape[1]
    start = np.r_[np.ones(d), np.zeros(int(shift) * d)]
    H = gram(B, z, r, shift)
    bounds = np.array([(0.4, 2.5)] * d + [(-1.0, 1.0)] * (len(start) - d))
    opt = minimize(
        objective,
        start,
        args=(B, H, ridge),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options=dict(gtol=1e-11, maxls=48, maxiter=800, maxcor=25, ftol=1e-15),
    )
    x = opt.x
    value, g = objective(x, B, H, ridge)
    gap = g @ (x - np.where(g > 0, bounds[:, 0], bounds[:, 1]))
    norm = np.abs(x - np.clip(x - g, *bounds.T)).max()
    if not -1e-10 <= gap <= 1.0e-5 or norm > 1.0e-5:
        raise RuntimeError(("First order bound failed", gap, norm, opt.message))
    a = B @ x[:d]
    shift_term = B @ x[d:] if shift else 0.0
    direct = (0.5 * ((a * z - shift_term) ** 2 + (a * r) ** 2) - np.log(a)).mean()
    np.testing.assert_allclose(
        direct, objective(x, B, H, 0.0)[0], rtol=1.0e-10, atol=1.0e-10
    )
    assert value <= objective(start, B, H, ridge)[0] + 1.0e-9
    return dict(
        inverse=x[:d].tolist(),
        shift=(x[d:] if shift else np.zeros(d)).tolist(),
        risk=direct,
        penalized=value,
        gap_nats=max(0.0, float(gap)),
        gradient=norm,
        initial=objective(start, B, H, ridge)[0],
        iterations=int(opt.nit),
        success=bool(opt.success),
        bound=int(np.sum(np.isclose(x, bounds[:, 0]) | np.isclose(x, bounds[:, 1]))),
    )


def controls(B, z, r):
    """No masked observations, their eligibility or quality flags enter here."""
    ones = np.ones((len(B), 1))
    return {
        "soft_global": fit(ones, z, r, False),
        "soft_scale": fit(B, z, r, False),
        "soft": fit(B, z, r),
        "teacher_mean": fit(B, z, np.zeros_like(r)),
    }


def data_view(size, lead, rich):
    """Flatten folds and members with a common ordering, preserving repeated sites."""
    views = []
    scale = read(cal.RAW)["scale"][lead]
    for f in range(dr.FOLDS):
        for si, seed in enumerate(dr.SEEDS):
            with dr.arrays((f, seed)) as view:
                pick = view["mask"].sum(1) == size
                assert pick.sum() == 2 * dr.N
                ii, jj = view["ix"], view["ids"]
                assert not view["mask"][:, jj].any()
                p = view["p"][pick, ..., lead].astype(float)
                s = view["s"][pick, ..., lead].astype(float) * scale
                gap = view["gap"][pick].astype(float)
            t = rich["p"][si, ..., lead][np.ix_(ii, jj)].astype(float)
            u = rich["s"][si, ..., lead][np.ix_(ii, jj)].astype(float) * scale
            truth = rich["y"][..., lead][np.ix_(ii, jj)].astype(float)
            valid = np.isfinite(truth) & (np.isfinite(truth).sum(0) >= 60)
            y = np.where(valid, truth, np.nan)
            views.append(
                np.column_stack(
                    [
                        p.ravel(),
                        s.ravel(),
                        gap.reshape(-1, 2),
                        *(np.broadcast_to(x, p.shape).ravel() for x in (t, u, y)),
                    ]
                )
            )
    return np.vstack(views)


def train(view, dense_fit):
    m, s, d, h, teacher, teacher_sd, y = view.T
    B = np.ascontiguousarray(cal.design(np.column_stack((d, h)), m, s))
    z, r = moments(m, s, teacher, teacher_sd)
    configs = controls(B, z, r)
    # The direct and control estimators below require measured 2024 references.
    valid = np.isfinite(y)
    assert valid.any()
    B0 = B[valid]
    configs["soft_matched"] = fit(B0, z[valid], r[valid])
    configs["supervised"] = fit(
        B0, (y[valid] - m[valid]) / s[valid], np.zeros(valid.sum())
    )
    assert set(configs) == set(NEW)
    configs["dense_fit"] = dense_fit
    configs["original"] = {"inverse": [1.0], "shift": [0.0]}
    rows = []
    for name, params in configs.items():
        mu, sd = cal.transform(m, s, B, params)
        soft = (
            0.5 * ((teacher - mu) ** 2 + teacher_sd**2) / sd**2 + np.log(sd / s)
        ).mean()
        if name in {"soft_global", "soft_scale", "soft"}:
            np.testing.assert_allclose(soft, params["risk"], rtol=1e-9, atol=1e-10)
        a = (mu[valid] - y[valid]) / sd[valid]
        rows.append(
            dict(
                model=name,
                views=len(s),
                labelled=len(a),
                expected=soft,
                nll=np.mean(np.log(sd[valid]) + 0.5 * (a * a + np.log(2 * np.pi))),
                bias=np.mean(mu[valid] - y[valid]),
                rmse=np.mean((mu[valid] - y[valid]) ** 2) ** 0.5,
                coverage=np.mean(np.abs(a) <= 1.6448536269514722),
                width=3.2897072539029444 * sd[valid].mean(),
            )
        )
    assert (
        configs["soft"]["penalized"]
        <= min(configs[k]["penalized"] for k in ("soft_scale", "soft_global")) + 1.0e-7
    )
    return configs, rows


def sources():
    paths = [
        HERE / "distill_fit.py",
        dr.SOURCE,
        dr.PLAN,
        cal.RAW,
        cal.OUT,
        HERE / "margin_cal.py",
    ]
    return {p.name: digest(p) for p in paths}


def run():
    dr.thin.open_plan()
    dr.verify()
    cal.check()
    assert read(cal.OUT)["code"] == digest(HERE / "margin_cal.py")
    dense = read(cal.OUT)["models"]
    with np.load(dr.mf.REF) as packet:
        rich = {k: packet[k] for k in ("p", "s", "y")}
    start = monotonic()
    results, summary = {}, []
    for size in dr.thin.SIZES:
        models = []
        for lead in range(7):
            x = data_view(size, lead, rich)
            cfg, rows = train(x, dense[lead]["affine_x"])
            models.append(cfg)
            summary.extend(dict(size=size, lead=lead, **row) for row in rows)
            print(
                size,
                lead,
                len(x),
                max(cfg[m]["gap_nats"] for m in NEW),
                round(monotonic() - start, 1),
                flush=True,
            )
        results[str(size)] = models
    table(DEV, pd.DataFrame(summary))
    dump(FIT, dict(sources=sources(), models=results, diagnostics=digest(DEV), ridge=P))


if __name__ == "__main__":
    run()
