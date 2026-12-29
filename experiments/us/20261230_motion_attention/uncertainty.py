"""Equal posterior means need not imply equal conditional probability forecasts."""

import numpy as np
import pandas as pd
from scipy.integrate import quad_vec
from scipy.linalg import solve
from scipy.special import ndtr, ndtri

from world import (
    HERE,
    OUT,
    MEAN,
    VELOCITY,
    GAPS,
    layout,
    draw,
    blocks,
    reports,
    sha,
    write_json,
)
from matched_field import gaussian

DEST = HERE / "uncertainty"
SLICES = {
    "on": slice(0, 2),
    "off": slice(2, 8),
    "pair_on": slice(8, 9),
    "pair_off": slice(9, 12),
    "mean": slice(12, 13),
}


def projection(h):
    m = np.eye(56)[h::7]
    return np.concatenate([m, m[::2] - m[1::2], m.mean(0, keepdims=True)])


def norm_loss(residual, var):
    return 0.5 * (np.log(2 * np.pi * var) + residual**2 / var)


def absolute(d, var):
    sd = np.sqrt(var)
    z = d / sd
    return d * (2 * ndtr(z) - 1) + sd * np.sqrt(2 / np.pi) * np.exp(-0.5 * z * z)


def normal(residual, var):
    width = 2 * ndtri(0.95) * np.sqrt(var)
    return dict(
        log=norm_loss(residual, var),
        crps=absolute(residual, var) - np.sqrt(var / np.pi),
        coverage=abs(residual) <= width / 2,
        width=np.broadcast_to(width, residual.shape),
    )


def quantile(p, d, a, b):
    # Means +d and -d relative to the common posterior mean.
    x = d + np.sqrt(a) * ndtri(p)
    y = -d + np.sqrt(b) * ndtri(p)
    lo, hi = np.minimum(x, y), np.maximum(x, y)
    for _ in range(38):
        mid = (lo + hi) * 0.5
        below = ndtr((mid - d) / np.sqrt(a)) + ndtr((mid + d) / np.sqrt(b)) < 2 * p
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return 0.5 * (lo + hi)


def mixture(e, d, a, b, bounds):
    lo, hi = bounds
    crps = 0.5 * (absolute(e - d, a) + absolute(e + d, b))
    cross = absolute(0.0, 2 * a) + absolute(0.0, 2 * b) + 2 * absolute(2 * d, a + b)
    return dict(
        log=np.log(2.0) - np.logaddexp(-norm_loss(e - d, a), -norm_loss(e + d, b)),
        crps=crps - 0.125 * cross,
        coverage=(lo <= e) & (e <= hi),
        width=hi - lo,
    )


def analytic(base, u):
    """Integrate over the scalar squared half-gap under the shared history law."""
    vg = base + u

    def fun(x):
        vm = base + u * x * x
        change = np.log(vm / vg)
        return (
            np.stack((change, change + vg / vm - 1))
            * np.exp(-x * x / 2)
            / np.sqrt(2 * np.pi)
        )

    val, err = quad_vec(fun, 0.0, 12.0, epsabs=1.0e-11)
    assert err < 1e-8
    assert val[0].max() < 1e-10 and val[1].min() > -1e-10
    return val


def conditional_geometry(grid, h):
    cp, bp, tp = blocks(grid, VELOCITY)
    cm, bm, tm = blocks(grid, -VELOCITY)
    np.testing.assert_array_equal(cp, cm)
    j = projection(h)

    def estimate(b, t):
        by = j @ b
        w = solve(cp, by.T, assume_a="pos").T
        return w, (j @ t @ j.T - w @ by.T)

    wp, vp = estimate(bp, tp)
    wm, vm = estimate(bm, tm)
    wg, vg = estimate((bp + bm) * 0.5, (tp + tm) * 0.5)
    half = (wp - wm) * 0.5
    u = half @ cp @ half.T
    np.testing.assert_allclose(wg, (wp + wm) * 0.5, atol=2e-12)
    np.testing.assert_allclose(vg, (vp + vm) * 0.5 + u, atol=1e-8)
    np.testing.assert_allclose(u.diagonal()[[0, 1, 8]], 0.0, atol=1e-12)
    assert min(vp.diagonal().min(), vm.diagonal().min()) > 0
    return wg, half, vp.diagonal(), vm.diagonal(), vg.diagonal(), u.diagonal()


def assess(k, mask):
    grid = layout(k, "line", mask)
    seed = [12908, k]
    m, g = draw(grid, seed, 256), gaussian(grid, seed, 256)
    np.testing.assert_array_equal(m.obs, g.obs)
    y = reports(grid, m.obs)
    rows, diagnostics = [], []
    cuts = ndtri(np.array([0.625, 0.75, 0.875])) ** 2
    for h in (0, 6):
        w, half, vp, vm, vg, u = conditional_geometry(grid, h)
        d = y @ half.T
        estimate = y @ w.T
        base = (vp + vm) * 0.5
        v = base + d * d
        bounds = tuple(quantile(p, d, vp, vm) for p in (0.05, 0.95))
        delta = analytic(base, u)
        bins = np.digitize(d**2 / np.maximum(u, 1e-10), cuts) + 1
        for kind, sl in SLICES.items():
            diagnostics.append(
                dict(
                    template=k,
                    mask=mask,
                    output=kind,
                    h=h,
                    v_gaussian=vg[sl].mean(),
                    v_mixture=v[:, sl].mean(),
                    sensitivity=u[sl].mean(),
                    mean_gap2=(d[:, sl] ** 2).mean(),
                    var_risk=(2 * u[sl] ** 2).mean(),
                    sample_var_risk=((v[:, sl] - vg[sl]) ** 2).mean(),
                    expected_M=delta[0, sl].mean(),
                    expected_G=delta[1, sl].mean(),
                )
            )
        for law, sample in (("M", m), ("G", g)):
            e = (sample.target - MEAN).reshape(len(y), -1) @ projection(h).T - estimate
            fits = {
                "constant": normal(e, vg),
                "moment": normal(e, v),
                "mixture": mixture(e, d, vp, vm, bounds),
            }
            for kind, sl in SLICES.items():
                for quartile in [0] if kind in ("on", "pair_on") else range(5):
                    use = (
                        np.ones_like(e[:, sl], dtype=bool)
                        if quartile == 0
                        else bins[:, sl] == quartile
                    )
                    if use.sum() == 0:
                        continue
                    for model, vals in fits.items():
                        rows.append(
                            dict(
                                template=k,
                                mask=mask,
                                world=law,
                                h=h,
                                output=kind,
                                model=model,
                                quartile=quartile,
                                n=int(use.sum()),
                                **{s: a[:, sl][use].mean() for s, a in vals.items()},
                            )
                        )
    return rows, diagnostics


def intervals(df):
    x = df.query("quartile==0 and output=='off' and h==0").pivot_table(
        index="template", columns=["model", "world"], values="log", aggfunc="mean"
    )
    original = x["moment"] - x["constant"]
    assert original.shape == (32, 2)
    d = original.to_numpy()
    est = d.mean(0)
    idx = np.random.default_rng(113081).integers(0, 32, (4096, 32))
    boots = d[idx].mean(1)
    se = boots.std(0, ddof=1)
    cv = np.quantile(np.max(np.abs((boots - est) / se), axis=1), 0.95)
    result = pd.DataFrame(
        dict(
            world=original.columns,
            effect=est,
            lo=est - cv * se,
            hi=est + cv * se,
            critical=cv,
        )
    )
    return original, result


def main():
    rows, diags = [], []
    for k in range(600, 632):
        for mask in GAPS:
            r, d = assess(k, mask)
            rows.extend(r)
            diags.extend(d)
    values = pd.DataFrame(rows)
    detail = pd.DataFrame(diags)
    assert np.isfinite(values.select_dtypes("number")).all().all()
    units, ci = intervals(values)
    cols = ["log", "crps", "coverage", "width"]
    by = ["world", "h", "output", "quartile", "model"]
    pooled = values.copy()
    pooled[cols] = pooled[cols].mul(pooled.n, axis=0)
    scores = pooled.groupby(by)[cols + ["n"]].sum()
    scores[cols] = scores[cols].div(scores.n, axis=0)
    theory = detail.drop(columns=["template", "mask"]).groupby(["h", "output"]).mean()
    DEST.mkdir(exist_ok=True)
    values.to_csv(
        OUT / "probability_per_template.csv", index=False, float_format="%.15g"
    )
    for key, df in (
        ("scores", scores),
        ("theory", theory),
        ("units", units),
        ("intervals", ci),
    ):
        df.to_csv(DEST / f"{key}.csv", index=key != "intervals", float_format="%.15g")
    write_json(
        DEST / "manifest.json",
        dict(
            sources={
                k: sha(HERE / k)
                for k in (
                    "world.py",
                    "matched_field.py",
                    "uncertainty.py",
                    "uncertainty_design.json",
                )
            },
            tables={p.name: sha(p) for p in sorted(DEST.glob("*.csv"))},
        ),
    )
    print(ci.to_string(index=False))
    print(theory.loc[(0, "off")])
    print(
        scores.reset_index()
        .query("h==0 and output=='off' and quartile==0")
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
