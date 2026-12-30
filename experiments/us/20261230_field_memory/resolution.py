"""Post-pilot, independently drawn geometries. See resolution_design.json."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.linalg import cho_solve, solve_triangular
from scipy.special import expit

from memory_fields import HERE, covariance, world
from theory_check import pair_cov, quantized_risk, four_cells


SLOTS = np.array(list(combinations(range(12), 3)))


def precision_panel():
    rows = []
    for template in range(22000, 22096):
        rng = np.random.default_rng([61752, template])
        d, b = rng.uniform(14, 22), rng.uniform(31, 41)
        for side, a in (("near", d), ("far", -d)):
            c = pair_cov((b - a, 0), (-a, 0))
            full = four_cells(c)
            for law in ("M", "G"):
                for bits in (1, 2, 3, 4, "full"):
                    if bits == "full":
                        r0, r1 = full["R10"], full["R11_" + law]
                        err = full["direct_check_abs"] if law == "M" else 0.0
                    else:
                        r0 = quantized_risk(c, bits, law == "G", with_b=False)
                        r1 = quantized_risk(c, bits, law == "G")
                        err = abs(r1 - quantized_risk(c, bits, law == "G", hermite=False))
                    rows.append([template, d, b, side, law, str(bits), r0, r1,
                                 r0-r1-full["R00"]+full["R01"], err])
    return pd.DataFrame(rows, columns="template d b side law bits no_B with_B J error".split())


def precision_summary(panel):
    assert panel.error.max() < 1e-7
    out = []
    for law, group in panel.groupby("law"):
        idx = ["template", "bits"]
        delta = group.pivot(index=idx, columns="side", values=["no_B", "with_B"])
        assert np.max(abs(delta.no_B.near - delta.no_B.far)) < 1e-9
        diff = (delta.with_B.near - delta.with_B.far).unstack()
        for bits in diff.columns:
            cost = diff[bits]
            assert np.min(abs(cost)) > 1e-6
            out.append([law, bits, len(cost), int((cost < 0).sum()),
                        int((cost*diff["1"] < 0).sum()), int((cost*diff.full < 0).sum()),
                        cost.mean(), cost.clip(lower=0).mean(), (-cost).clip(lower=0).mean(),
                        np.where(cost*diff.full < 0, abs(cost), 0).mean()])
    return pd.DataFrame(out, columns=("law bits N near_wins flips_vs_one flips_vs_full "
                                     "near_minus_far regret_near regret_far regret_full").split())


def conditional(cov, keep, indices):
    root = np.linalg.cholesky(cov[np.ix_(keep, keep)])
    cross = cov[np.ix_(keep, indices)]
    return cov[np.ix_(indices, indices)] - cross.T @ cho_solve((root, True), cross)


def costs(cov, history, a, y):
    # Schur complement of common records followed by all 220 candidate triples.
    resid = conditional(cov, history, np.r_[a, y])
    block = resid[SLOTS[:, :, None], SLOTS[:, None, :]]
    cross = resid[SLOTS, len(a):]
    orig = resid.diagonal()[len(a):].mean()
    gain = (cross * np.linalg.solve(block, cross)).sum(1).mean(1)
    full = conditional(cov, np.r_[history, a], y).diagonal().mean()
    return np.r_[orig-gain, orig, full]


def mixture_risk(cs, samples, keep, y):
    post, log, mu = [], [], []
    x = samples[:, keep]
    for cov in cs:
        root = np.linalg.cholesky(cov[np.ix_(keep, keep)])
        cross = cov[np.ix_(keep, y)]
        w = cho_solve((root, True), cross)
        post.append(cov.diagonal()[y] - (cross*w).sum(0))
        white = solve_triangular(root, x.T, lower=True, check_finite=False)
        log.append(-.5 * (white*white).sum(0) - np.log(root.diagonal()).sum())
        mu.append(x @ w)
    p = expit(log[0]-log[1])
    ambiguity = np.mean((p*(1-p))[:, None] * (mu[0]-mu[1])**2)
    return np.mean(post) + ambiguity


def schedule(template, layout, gap):
    grid = world.layout(template, layout, gap)
    early = np.flatnonzero(grid.mask[:, -2])
    assert len(early) == 12
    # Build C and A without using the last column of the legacy mask.
    old = world.spacetime(grid.xy, world.HOURS[:-2])[grid.mask[:, :-2].ravel()]
    coords = np.vstack([old, world.spacetime(grid.xy[early], [-1, 0]).reshape(12, 2, 3)
                        .transpose(1, 0, 2).reshape(24, 3), np.c_[grid.q[2:], np.zeros(6)]])
    history = np.arange(len(old))
    a = np.arange(12) + len(old)
    perm = np.random.default_rng([12372, template]).permutation(a+12)
    masks = [np.roll(perm, i)[:8] for i in range(12)]
    return coords, history, a, masks, np.arange(len(coords)-6, len(coords)), early


def unit(template, layout, gap, n=512):
    if n < 2 or n % 2:
        raise ValueError("even number of paired paths required")
    coords, history, a, masks, y, sites = schedule(template, layout, gap)
    cs = covariance(coords, "M")
    for c in cs:
        i = np.arange(y[0])
        c[i, i] += 9
    pooled = np.mean(cs, axis=0)
    u = costs(pooled, history, a, y)
    v = np.mean([costs(pooled, np.r_[history, b], a, y) for b in masks], axis=0)
    choice = dict(E=u[:-2].argmin(), R=v[:-2].argmin(), P=(u+v)[:-2].argmin(),
                  none=len(SLOTS), full=len(SLOTS)+1)
    z = np.random.default_rng([71806, template]).normal(size=(n, y[0]))
    samples = np.vstack([z[i::2] @ np.linalg.cholesky(c[:y[0], :y[0]]).T
                         for i, c in enumerate(cs)])
    rows, cache = [], {}
    for policy, ix in choice.items():
        ids = (np.arange(12) if policy == "full" else np.array([], int)
               if policy == "none" else SLOTS[ix])
        if ix not in cache:
            state = np.r_[history, a[ids]]
            r0 = mixture_risk(cs, samples, state, y)
            r1 = np.mean([mixture_risk(cs, samples, np.r_[state, b], y) for b in masks])
            cache[ix] = (r0, r1)
        for reader, (no, yes) in (("G_linear", (u[ix], v[ix])), ("M_posterior", cache[ix])):
            rows.append([template, layout, gap, reader, policy, ".".join(map(str, sites[ids])),
                         no, yes, no-yes])
    return rows


def network_panel():
    rows = []
    for i, template in enumerate(range(22096, 22144)):
        layout = ("open", "cluster", "line", "narrow")[i % 4]
        for gap in world.GAPS:
            rows.extend(unit(template, layout, gap))
    return pd.DataFrame(rows, columns="template layout gap reader policy sites no_B with_B gain".split())


def network_summary(panel):
    out = []
    for (reader, layout), group in panel.groupby(["reader", "layout"]):
        df = group.set_index(["template", "gap", "policy"]).unstack()
        for control in ("E", "R", "none", "full"):
            effect = lambda var: (df[var]["P"]-df[var][control]).mean()
            out.append([reader, layout, control, len(df)//2, len(df),
                        int((df.sites.P != df.sites[control]).sum()),
                        effect("no_B"), effect("with_B"), effect("gain")])
    return pd.DataFrame(out, columns=("reader layout control templates conditions changed "
                                      "delta_no_B delta_B D").split())


if __name__ == "__main__":
    for task, panel, summarize in (("precision", precision_panel, precision_summary),
                                    ("network", network_panel, network_summary)):
        data = panel()
        summary = summarize(data)
        for name, results in (("units", data), ("summary", summary)):
            results.to_csv(HERE/"pilot"/f"{task}_{name}.csv", index=False, float_format="%.12g")
        print(summary.to_string(index=False), flush=True)
