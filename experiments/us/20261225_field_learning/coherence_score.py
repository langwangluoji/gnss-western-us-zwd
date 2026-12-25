"""Score adaptive spatial shares while preserving every single-site forecast."""

import numpy as np
import pandas as pd
from functools import lru_cache
from time import monotonic
from domain import table, read, HERE
from catalog import PRED, SEEDS
from coherence import adjust, PARENT
from coherence_issue import FILES, NAMES, parameters, evidence
from likelihood import matrices, atoms
from innovations import trajectory
from field_law import mean_variance, score_parts
from law_intervals import crps
from resampling import Blocks, stats, DRAWS
from point_analysis import eligible_mask

METHODS = (PARENT, *NAMES)
FAMILY = tuple("combined-" + k for k in (PARENT, "support", "spread"))
INTERVAL = 1.6448536269514722


def laws(g, q, mask):
    weights, b = parameters()[:2]
    M = matrices(g.astype(float), q.astype(float))
    unique, index = np.unique(mask, axis=0, return_inverse=True)
    index = index.ravel()
    n = len(q)

    @lru_cache(maxsize=16)
    def S(k):
        atoms_here = atoms(M, unique[k])
        a = (weights @ atoms_here.reshape(len(atoms_here), -1)).reshape(7, n, n)
        a[:, np.arange(n), np.arange(n)] = 1.0
        return a

    return b, lambda i: S(int(index[i]))


def one(y, mu, sd, lower, S, audit=False):
    """Chain rule contributions by lead. Each row conditions on all earlier rows."""
    e = y - mu
    z = e / sd
    u = np.linalg.solve(lower, z[..., None])[..., 0].T
    chol = np.linalg.cholesky(S)
    solved = np.linalg.solve(chol, u[..., None])[..., 0]
    volume = (np.log(sd) + np.log(np.diagonal(lower, axis1=-2, axis2=-1))).mean(0)
    log_scale = volume + np.log(np.diagonal(chol, axis1=-2, axis2=-1)).mean(-1)
    quadratic = np.square(solved).mean(-1)
    nll = 0.5 * np.log(2 * np.pi) + log_scale + 0.5 * quadratic
    if audit:
        np.testing.assert_allclose(
            score_parts(y, mu, sd, lower, S),
            [nll.mean(), log_scale.mean(), quadratic.mean()],
            atol=1.0e-10,
            rtol=1.0e-10,
        )
    average = mean_variance(sd, lower, S)
    err = e.mean(0)
    output = dict(
        nll=nll.mean(),
        log_scale=log_scale.mean(),
        quadratic=quadratic.mean(),
        sites=len(y),
    )
    for k, value in enumerate(nll):
        output[f"factor{k}"] = value
    for lead in (0, 6):
        v = average[lead]
        r = err[lead]
        output.update(
            {
                f"mean_se{lead}": r * r,
                f"mean_var{lead}": v,
                f"mean_cover{lead}": float(abs(r) <= INTERVAL * np.sqrt(v)),
                f"mean_width{lead}": 2 * INTERVAL * np.sqrt(v),
                f"mean_crps{lead}": crps(r, np.sqrt(v)),
                f"mean_nll{lead}": 0.5 * (np.log(2 * np.pi * v) + r * r / v),
            }
        )
    return output


def records(sample, y, lat, subsample=None):
    ts = sample["ts"]
    mask = np.isfinite(sample["z"][ts - int(sample["start"])])
    b, prior = laws(sample["g"], sample["q"], mask)
    target = np.where(eligible_mask(y)[None], y, np.nan).astype(float)
    cal = np.array(read(HERE / "dependence_fit.json")["scale"])
    regions = {
        "network": np.ones(len(lat), bool),
        "north": lat >= 37.75,
        "south": lat < 37.75,
    }
    complete = np.isfinite(target).all(-1)
    rows = []
    start = monotonic()
    for seed in SEEDS:
        with np.load(PRED / f"continued_{seed}.npz") as pack:
            p, s, f, r = [pack[k].astype(float) for k in ("p", "s", "f", "r")]
        with np.load(FILES / f"shares_{seed}.npz") as pkt:
            for name in ("ts", "names"):
                np.testing.assert_array_equal(pkt[name], sample[name])
            shares = {name: pkt[name] for name in NAMES}
        for step, i in enumerate(range(len(ts)) if subsample is None else subsample):
            C = prior(i)
            L = np.linalg.cholesky(trajectory(f[i], r[i]))
            for group, sub in regions.items():
                valid = complete[i] & sub
                if valid.sum() < 8:
                    continue
                base = C[:, valid][:, :, valid]
                args = (target[i, valid], p[i, valid], s[i, valid] * cal, L[valid])
                for name in METHODS:
                    cov = (
                        base
                        if name == PARENT
                        else adjust(base, shares[name][i, valid].T, b)
                    )
                    row = one(*args, cov, audit=(step < 2))
                    rows.append(dict(idx=i, group=group, model=name, seed=seed, **row))
            if (step + 1) % 500 == 0:
                print(seed, step + 1, round(monotonic() - start, 1), flush=True)
    return pd.DataFrame(rows)


def intervals(df, b, seeds=SEEDS):
    meta = ("idx", "group", "model", "seed")
    cols = [k for k in df.columns if k not in meta]
    ci = []
    for group, rows in df.groupby("group"):
        idx = np.sort(rows.idx.unique())
        index = pd.MultiIndex.from_product(
            [idx, seeds, METHODS], names=["idx", "seed", "model"]
        )
        a = rows.set_index(index.names).reindex(index)[cols].to_numpy()
        assert np.isfinite(a).all() and len(a) == len(rows)
        data = a.reshape(len(idx), len(seeds), len(METHODS), -1).mean(1)
        values = np.zeros((len(b.t), len(METHODS) * len(cols)))
        counts = np.zeros((len(b.t), 1))
        values[idx] = data.reshape(len(idx), -1)
        counts[idx] = 1
        samples = b.series(values, counts).reshape(len(b.B), len(METHODS), -1)
        for i, name in enumerate(cols):
            panel = dict(zip(METHODS, samples[:, :, i].T))
            if name != "sites":
                for tag in (PARENT, "support", "spread", "shuffled"):
                    panel["combined-" + tag] = panel["combined"] - panel[tag]
                panel["support-" + PARENT] = panel["support"] - panel[PARENT]
                panel["spread-" + PARENT] = panel["spread"] - panel[PARENT]
            family = FAMILY if name == "nll" and group == "network" else None
            ci.append(
                stats(panel, simultaneous=family).assign(
                    group=group, metric=name, issues=len(idx)
                )
            )
    return pd.concat(ci, ignore_index=True)


def run(sample, y, lat, folder):
    evidence()
    df = records(sample, y, lat)
    summary = (
        df.drop(columns="idx")
        .groupby(["group", "model", "seed"], as_index=False)
        .mean()
    )
    ci = intervals(df, Blocks(sample["ts"], sample["q"], draws=DRAWS))
    parents = pd.read_csv(folder / "field.csv")
    for _, row in parents[parents.model == PARENT].iterrows():
        sub = ci[(ci.group == row.group) & (ci.name == PARENT)].set_index("metric")
        for col in sub.index:
            if not col.startswith("factor"):
                np.testing.assert_allclose(
                    sub.loc[col, "estimate"], row[col], atol=1e-8, rtol=1e-8
                )
        assert sub.issues.nunique() == 1 and sub.issues.iloc[0] == row.issues_per_fit
    t = ci.pivot_table(index=["name", "group"], columns="metric", values="estimate")
    np.testing.assert_allclose(
        t.nll, t[[f"factor{k}" for k in range(7)]].mean(axis=1), atol=1.0e-11
    )
    table(folder / "coherence_seed.csv", summary)
    table(folder / "coherence_ci.csv", ci)
    print("Site-varying innovation shares checked", len(df), flush=True)
