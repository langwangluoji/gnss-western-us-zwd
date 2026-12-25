"""Support diagnostics for the issued field. All observations passed by callers."""

from time import monotonic
import numpy as np
import pandas as pd

from assess_law import BASE
from catalog import PRED, SEEDS
from domain import HERE, digest, read, table
from forecast_pairs import geometry, LEADS, METHODS as STORED, cached
from law_intervals import pooled
from point_analysis import eligible_mask
from positive_law import (
    setup,
    intervals,
    marginal,
    cross,
    clipped_cross,
    METHODS,
    DRY,
    BANDS,
)
from resampling import Blocks, DRAWS, ratio, stats

MEASURES = (
    "crps",
    "cover90",
    "width90",
    "bias",
    "rmse",
    *("brier" + str(c) for c in BANDS),
)


def forecasts():
    for seed in SEEDS:
        f = PRED / f"continued_{seed}.npz"
        assert digest(f) == read(f.with_suffix(".json"))["data"]
        with np.load(f) as a:
            m = a["p"].astype(float)
            s = a["s"].astype(float) * np.asarray(BASE["scale"])
        assert m.shape == s.shape == (2676, 150, 7)
        yield seed, m, s


def subset(valid, mass):
    yield "all", valid
    if np.any(valid & (mass > DRY)):
        yield "over_1pct", valid & (mass > DRY)


def prior():
    """Complete pre-verification inventory. Each summary averages one fitted law."""
    rows = []
    for seed, m, s in forecasts():
        for h in range(7):
            p, r = m[..., h], s[..., h]
            cfg = setup(p, r)
            prob = cfg["below"]
            bounds = intervals(p, r, cfg)
            widths = {k: hi - lo for k, (lo, hi) in bounds.items()}
            for group, keep in subset(np.ones(p.shape, bool), prob):
                z = prob[keep]
                quant = np.quantile(z, [0.5, 0.90, 0.95, 0.99, 0.999])
                rows.append(
                    dict(
                        seed=seed,
                        lead=h,
                        subset=group,
                        n=int(keep.sum()),
                        min_mean=p[keep].min(),
                        p_negative=z.mean(),
                        maximum=z.max(),
                        **dict(zip(("median", "p90", "p95", "p99", "p999"), quant)),
                        fraction_1pct=(z > 0.01).mean(),
                        fraction_5pct=(z > 0.05).mean(),
                        mean_shift=cfg["shift"][keep].mean(),
                        max_mean_shift=cfg["shift"][keep].max(),
                        variance_change=(cfg["variance"][keep] - r[keep] ** 2).mean(),
                        **{"width90_" + k: v[keep].mean() for k, v in widths.items()},
                        clipped_crps_gain=cfg["gain"][keep].mean(),
                        largest_clipped_gain=cfg["gain"][keep].max(),
                    )
                )
    df = pd.DataFrame(rows)
    assert len(df[df.subset == "all"]) == 14 and df.min_mean.min() > 0
    table(HERE / "positive_design.csv", df)


def estimates(y, m, s, blocks):
    """Bootstrapped pooled metrics for all valid sites, then member-specific strata."""
    mass, values = marginal(y, m, s)
    valid = np.isfinite(y)
    raw = []
    for label, ok in subset(valid, mass):
        for name, result in values.items():
            row = {k: v[ok].mean() for k, v in result.items()}
            row["rmse"] = np.sqrt(row["rmse"])
            raw.append(dict(subset=label, law=name, n=ok.sum(), **row))
    shape = (len(blocks.time), len(blocks.space))
    route = blocks.t[:, None] * shape[1] + blocks.s[None, :]
    idx = route[valid]
    columns = [np.bincount(idx, minlength=np.prod(shape))]
    for key in METHODS:
        for k in MEASURES:
            columns.append(
                np.bincount(
                    idx, weights=values[key][k][valid], minlength=np.prod(shape)
                )
            )
    sums = pooled(np.stack(columns, -1).reshape(*shape, -1), blocks.B, blocks.A)
    scores = ratio(sums[:, 1:], sums[:, :1]).reshape(len(sums), len(METHODS), -1)
    scores[..., MEASURES.index("rmse")] = np.sqrt(scores[..., MEASURES.index("rmse")])
    for j, key in enumerate(METHODS):
        single = next(r for r in raw if r["law"] == key and r["subset"] == "all")
        np.testing.assert_allclose(
            scores[0, j], [single[k] for k in MEASURES], rtol=1e-11, atol=1e-11
        )
    return raw, scores


def summaries(h, results):
    scores = np.mean(results, axis=0)
    out = []
    for i, k in enumerate(MEASURES):
        values = {name: scores[:, j, i] for j, name in enumerate(METHODS)}
        for tag in METHODS[1:]:
            values[tag + "-gaussian"] = values[tag] - values["gaussian"]
        summary = stats(values)
        out.append(summary.assign(lead=h, metric=k))
    return pd.concat(out, ignore_index=True)


def pair_rows(q, y, m, s, archive):
    """Field covariance on the same complete pairs as the increment experiment."""
    i, j, d, _ = geometry(q)
    ids = np.flatnonzero((d > 0) & (d <= 150))
    a, b = i[ids], j[ids]
    k = STORED.index("field_ml")
    for pos, h in enumerate(LEADS):
        u, v = np.nonzero(np.isfinite(y[:, a, h]) & np.isfinite(y[:, b, h]))
        if not len(u):
            continue
        left, right = a[v], b[v]
        rho = archive[u, pos, k, ids[v]].astype(float)
        z1, z2 = m[u, left, h] / s[u, left, h], m[u, right, h] / s[u, right, h]
        lower = setup(m[..., h], s[..., h])["below"]
        mass = np.maximum(lower[u, left], lower[u, right])
        realized = (y[u, left, h] - y[u, right, h]) ** 2 / 2
        store = {key: [] for key in METHODS}
        gap = 0.0
        for start in range(0, len(u), 65536):
            t = slice(start, start + 65536)
            one, two = (u[t], left[t], h), (u[t], right[t], h)
            parts = cross(m[one], s[one], m[two], s[two], rho[t], order=24)
            alt = clipped_cross(z1[t], z2[t], rho[t], order=48)
            prev = parts["clipped"]["covariance"] / (s[one] * s[two])
            gap = max(gap, float(np.max(np.abs(prev - alt))))
            for name, r in parts.items():
                store[name].append(np.stack([r["correlation"], r["semivariance"]], 1))
        if gap >= 1.0e-8:
            raise ArithmeticError("Support quadrature did not converge")
        for name in METHODS:
            corr, sv = np.concatenate(store[name], axis=0).T
            for group, keep in subset(np.ones(len(u), bool), mass):
                delta = np.abs(corr[keep] - rho[keep])
                yield dict(
                    lead=h,
                    subset=group,
                    law=name,
                    n=int(keep.sum()),
                    latent_r=rho[keep].mean(),
                    conditional_r=corr[keep].mean(),
                    mean_abs_change=delta.mean(),
                    max_abs_change=delta.max(),
                    observed_gamma=realized[keep].mean(),
                    predicted_gamma=sv[keep].mean(),
                    max_quadrature_gap=gap,
                )


def compare(df, baseline):
    match = baseline[(baseline.design == "space") & (baseline.band == "near")]
    for h, g in df[(df.subset == "all") & (df.law == "gaussian")].groupby("lead"):
        assert len(g) == len(SEEDS)
        a = match[match.h == h].set_index("name")
        assert a.records.eq(g.n.iloc[0]).all() and g.n.nunique() == 1
        for k, v in [
            ("observed_gamma", "observed_gamma"),
            ("field_ml_gamma", "predicted_gamma"),
            ("field_ml_conditional", "conditional_r"),
        ]:
            np.testing.assert_allclose(
                g[v].mean(), a.loc[k, "estimate"], rtol=2e-10, atol=1e-10
            )


def run(sample, y, lat, folder, draws=DRAWS):
    begin = monotonic()
    y = np.where(eligible_mask(y)[None], y, np.nan).astype(float)
    blocks = Blocks(sample["ts"], sample["q"], draws=draws)
    members = []
    rows = []
    draws_by_h = [[] for _ in range(7)]
    for seed, m, s in forecasts():
        assert y.shape == m.shape
        for h in range(7):
            raw, sim = estimates(y[..., h], m[..., h], s[..., h], blocks)
            draws_by_h[h].append(sim)
            members.extend(dict(seed=seed, lead=h, **r) for r in raw)
        rows.extend(
            dict(seed=seed, **r) for r in pair_rows(sample["q"], y, m, s, cached(seed))
        )
        print("support transforms", seed, round(monotonic() - begin, 1), flush=True)
    frame = pd.DataFrame(rows)
    compare(frame, pd.read_csv(folder / "moment_ci.csv"))
    table(folder / "positive_pairs.csv", frame)
    table(folder / "positive_members.csv", pd.DataFrame(members))
    table(
        folder / "positive_scores.csv",
        pd.concat(
            [summaries(k, x) for k, x in enumerate(draws_by_h)], ignore_index=True
        ),
    )


if __name__ == "__main__":
    prior()
