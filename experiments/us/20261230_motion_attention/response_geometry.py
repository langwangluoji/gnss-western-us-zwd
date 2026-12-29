"""Conditional prediction changes. Divide only after pooling paired second moments."""

import argparse
import numpy as np
import pandas as pd

from cubic import right
from posterior_integral import energies
from training_moments import estimated_blocks, filters, verify_or_write
from world import HERE, VELOCITY, CASES, GAPS, blocks, layout

DEST = HERE / "response"
FILES = (
    "response_design.json",
    "response_geometry.py",
    "innovation/units.csv",
    "innovation/summary.csv",
    "innovation_design.json",
    "moments/estimates.csv",
    "moment_design.json",
    "training_moments.py",
    "world.py",
    "integral/innovation_units.csv",
    "posterior_integral.py",
    "cubic.py",
)
KEYS = ["backbone", "arm", "output", "h"]
STATS = ["information", "response", "alignment"]


def ratios(i, d, a):
    i, d, a = np.broadcast_arrays(i, d, a)
    if not np.all((i > 0) & (d >= 0) & (a * a <= i * d + 1e-10)):
        raise ValueError("infeasible conditional moments")
    r = np.sqrt(d / i)
    c = np.divide(a, np.sqrt(i * d), out=np.full(r.shape, np.nan), where=d > 0)
    frac = (2 * a - d) / i
    proj = c * c
    scale = (r - c) ** 2
    np.testing.assert_allclose(frac[d > 0], (proj - scale)[d > 0], atol=1e-10)
    return dict(
        r=r, c=c, fraction=frac, projection=proj, orthogonal=1 - proj, mismatch=scale
    )


def neural():
    units = pd.read_csv(HERE / "innovation/units.csv")
    ix = np.random.default_rng(811091).integers(0, 24, size=(4096, 24))
    rows = []
    for key, panel in units.groupby(KEYS):
        results = {}
        for mask in GAPS:
            w = panel[panel["mask"] == mask].groupby("template")
            assert list(w.groups) == list(range(200, 224))
            assert (w.seed.nunique() == 2).all() and (w.size() == 2).all()
            x = w[STATS].mean().to_numpy()
            all_moments = np.vstack((x.mean(0), x[ix].mean(1)))
            results[mask] = pd.DataFrame(ratios(*all_moments.T))
        results["block_minus_spread"] = results["block"] - results["spread"]
        for mask, t in results.items():
            for metric, values in t.items():
                lo, hi = np.quantile(values.values[1:], [0.025, 0.975])
                rows.append(
                    dict(zip(KEYS, key))
                    | dict(
                        mask=mask, metric=metric, estimate=values.iloc[0], lo=lo, hi=hi
                    )
                )
    result = pd.DataFrame(rows)
    cond = "metric=='fraction'"
    sort = KEYS + ["mask"]
    base = pd.read_csv(HERE / "innovation/summary.csv")
    pd.testing.assert_frame_equal(
        result.query(cond).set_index(sort).sort_index(),
        base.query(cond).set_index(sort).sort_index(),
        rtol=1e-10,
        atol=1e-10,
    )
    return result


def residual(cs, bs, ts):
    """Mean posterior covariance, allowing the target to include observed variables."""
    z, wt, _ = energies(cs, bs)
    c, b, t = (sum(a) / 2 for a in (cs, bs, ts))
    cov = t - right(b, c) @ b.T - (z * (1 - wt)) @ z.T
    return 0.5 * (cov + cov.T)


def conditional_blocks(cs, bs, ts, idx):
    """Joint residual of [X,Y] given shared observations Y[idx], and X given all Y."""
    joint = [np.block([[t, b], [b.T, c]]) for c, b, t in zip(cs, bs, ts, strict=True)]
    partial_c = [s[idx][:, idx] for s in cs]
    partial_b = [np.vstack((b[:, idx], c[:, idx])) for b, c in zip(bs, cs, strict=True)]
    cov = residual(partial_c, partial_b, joint)
    full = residual(cs, bs, ts)
    np.testing.assert_allclose(cov[len(full) :][idx], 0, atol=1e-9)
    return cov, full


def for_rule(cov, full, f, t):
    """D = V(Z|C), A = averaged Cov(X,Z|C) and H = V(X|C) - V(X-Z|C)."""
    n = len(full)

    def avg(x):
        return np.trace(t @ x @ t.T) / len(t)

    shared = avg(cov[:n, :n])
    i = shared - avg(full)
    d = avg(f @ cov[n:, n:] @ f.T)
    a = avg(cov[:n, n:] @ f.T)
    error = np.hstack((np.eye(n), -f))
    h = shared - avg(error @ cov @ error.T)
    np.testing.assert_allclose(h, 2 * a - d, atol=1e-9)
    return dict(information=i, response=d, alignment=a, useful=h, shared=shared)


def analytic_units():
    est = pd.read_csv(HERE / "moments/estimates.csv").query("law=='M' and status=='ok'")
    rows = []
    for k in range(200, 224):
        for geo, mask in CASES:
            g = layout(k, geo, mask)
            other = layout(k, geo, GAPS[1 - GAPS.index(mask)])
            idx = other.mask[g.mask]
            assert len(idx) == 132 and idx.sum() == 100
            cs, bs, ts = zip(*(blocks(g, s * VELOCITY) for s in (1, -1)), strict=True)
            cov, full = conditional_blocks(cs, bs, ts, idx)
            rules = [("linear", 0, right(sum(bs), sum(cs)))]
            for r in est.itertuples():
                c, b = estimated_blocks(g, r)
                rules.append(("moments", r.seed, right(b, c)))
            for name, seed, f in rules:
                for h, output, t in filters():
                    rows.append(
                        dict(
                            template=k,
                            layout=geo,
                            mask=mask,
                            output=output,
                            h=h,
                            method=name,
                            seed=seed,
                        )
                        | for_rule(cov, full, f, t)
                    )
    result = pd.DataFrame(rows)
    keys = ["template", "layout", "mask", "output", "h"]
    ref = pd.read_csv(HERE / "integral/innovation_units.csv").rename(
        columns={"target": "output"}
    )
    joined = result.merge(ref, on=keys, validate="many_to_one")
    assert len(joined) == len(result) == len(ref) * (1 + len(est))
    for name in ("shared", "information"):
        np.testing.assert_allclose(
            joined[name + "_x"], joined[name + "_y"], atol=1e-9, rtol=1e-9
        )
    return result


def analytic_summary(units):
    keys = ["method", "output", "h", "mask"]
    means = units.groupby(keys, as_index=False)[STATS + ["useful"]].mean()
    return means.assign(**ratios(*means[STATS].to_numpy().T))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    check = p.parse_args().verify
    nets = neural()
    print(
        nets.query("output=='point' and h==0 and mask!='block_minus_spread'")
        .pivot(index=["backbone", "arm", "mask"], columns="metric", values="estimate")
        .round(5)
        .to_string()
    )
    units = analytic_units()
    linear = analytic_summary(units)
    print(linear.query("output=='point' and h==0").round(5).to_string(index=False))
    verify_or_write(
        DEST,
        FILES,
        {"neural.csv": nets, "linear_units.csv": units, "linear.csv": linear},
        check,
        "Conditional responses under M. Paired neural draws and integrated linear moments. "
        "Projection uses an unrestricted retrospective scalar per population. No predictor changed.",
    )


if __name__ == "__main__":
    main()
