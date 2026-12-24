"""Paired, calendar-aligned inference. No archive lookup in this module."""

import numpy as np
import pandas as pd
from networks import ALL, AREAS, COHORTS
from verification import ENDPOINTS, LEADS, statistics, collapse
from intervals import blocks, intervals, combine, signflip, prefix, REPS
from archive_design import SEED
from rooted import components, identity, replicates
from resampling import Sampler, station_stat

FAST = ("short", "week_west")
MEANS = ("D1-30", "D1-90")
LATE = ("D8-30", "D30", "D31-90", "D90")
CORE = [
    (b, "short", e)
    for e in ("D1", "D1-7", *MEANS)
    for b in ("season", "persistence", "week_west", "split", "gru")
]
CORE.extend([("season", m, e) for e in LATE for m in ("split", "gru")])
HELD = [(b, "short", e) for e in MEANS for b in ("season", "persistence")]
DAILY = [
    (b, m, f"D{i}")
    for m in (*FAST, "split", "gru")
    for i in range(1, 8 if m in FAST else 91)
    for b in ("season", "persistence")
]
TERMS = [(k, m, e) for m in FAST for e in MEANS for k in ("early_self", "early_cross")]
assert len(CORE) == 28 and len(DAILY) == 388 and len(TERMS) == 8


def band_means(p, trajectory):
    """Sum each scored window directly so its rounding cannot depend on earlier days."""
    from spec import BANDS

    def one(i, j):
        a = trajectory[..., i - 1 : j]
        mask = p.valid[..., i - 1 : j]
        return np.where(mask, a, 0.0).sum(-1, dtype=float) / np.maximum(1, mask.sum(-1))

    return np.stack([one(*BANDS[k]) for k in ENDPOINTS], axis=-1)


def estimates(p, paths, columns, daily, weights, device):
    axis = LEADS if daily else ENDPOINTS
    keep = p.keep(daily=daily)
    obs = p.yday if daily else p.yband
    means = {}
    replicates = {}
    rows = []
    support = keep.sum(0)
    counts = (support > 0).sum(0)
    assert counts.min() > 0
    sim = Sampler(keep, weights, device)
    for k in ALL:
        a = paths[k] if daily else band_means(p, paths[k])
        err = a.astype(float) - obs
        sq = np.where(keep, err * err, 0.0)
        station = np.sqrt(np.sum(sq, 0) / np.maximum(1, support))
        means[k] = np.sum(station, 0) / counts
        replicates[k] = sim.evaluate(sq)
        oracle = station_stat(sq, keep, weights[:4])
        np.testing.assert_allclose(replicates[k][:4], oracle, atol=5e-6, rtol=2e-6)
        if not daily:
            scored = collapse(statistics(a, obs, keep))
            np.testing.assert_allclose(scored["rmse"], means[k], atol=1e-10, rtol=0.0)
            rows.append(pd.DataFrame(dict(model=k, endpoint=axis, **scored)))
        else:
            rows.append(
                pd.DataFrame(
                    dict(
                        model=k,
                        endpoint=axis,
                        rmse=means[k],
                        sites=counts,
                        records=support.sum(0),
                    )
                )
            )
    vals, simulated = [], []
    for base, k, e in columns:
        j = axis.index(e)
        vals.append(means[base][j] - means[k][j])
        simulated.append(replicates[base][:, j] - replicates[k][:, j])
    for k in FAST:
        idx = list(range(7, 90)) if daily else [axis.index(e) for e in LATE]
        np.testing.assert_array_equal(means[k][idx], means["season"][idx])
        np.testing.assert_allclose(
            replicates[k][:, idx], replicates["season"][:, idx], rtol=0, atol=1e-8
        )
    return (
        np.array(vals),
        np.stack(simulated, axis=1),
        pd.concat(rows, ignore_index=True),
    )


def assess(p, paths, device="cpu", reps=REPS):
    masks = blocks(p.year, p.n, 90, reps)
    a, b, windows = estimates(p, paths, CORE, False, masks, "cpu")
    x, y, daily = estimates(p, paths, DAILY, True, masks, device)
    vals = []
    draws = []
    pieces = []
    for k in FAST:
        for e in MEANS:
            n = int(e.split("-")[1])
            keep = p.keep()[..., ENDPOINTS.index(e)]
            q, s = components(p.yday, paths["season"], paths[k], keep, 7, n)
            desc = identity(q, s)
            assert desc["later_added"] == 0
            w = windows[windows.endpoint == e].set_index("model")
            np.testing.assert_allclose(
                desc["total"],
                w.at["season", "rmse"] - w.at[k, "rmse"],
                rtol=0,
                atol=1e-9,
            )
            u = replicates(q, s, masks)
            np.testing.assert_allclose(u[:, 0] + u[:, 1], u[:, 3], rtol=0, atol=5e-8)
            pieces.append(dict(model=k, endpoint=e, **desc))
            vals.extend([desc["early_self"], desc["early_cross"]])
            draws.append(u[:, :2])
    panel = np.concatenate([a, x, np.asarray(vals)])
    sims = np.concatenate([b, y, *draws], axis=1)
    assert sims.shape == (reps, len(CORE + DAILY + TERMS))
    assert np.isfinite(sims).all()
    return panel, sims, windows, daily, pd.DataFrame(pieces)


def mix(places, kind="regions"):
    """Weights sum to one across included panels. Merge duplicate geographies first."""
    assert kind in ("regions", "pacific", "lists") or kind in AREAS
    selected = [
        i
        for i, (g, reg) in enumerate(places)
        if (g == "pacific" if kind == "pacific" else reg != kind)
    ]
    assert selected
    n = np.zeros(len(places))
    for i in selected:
        n[i] = (
            1.0
            if kind == "lists"
            else 1.0 / sum(places[j][1] == places[i][1] for j in selected)
        )
    return n / n.sum()


def summarize_windows(frame):
    keys = ["study", "region", "year", "model", "endpoint"]
    g = frame.set_index(keys).sort_index()
    assert not frame.duplicated(keys).any()
    data = []
    for (model, e), gr in g.groupby(level=["model", "endpoint"]):
        x = gr.reset_index()
        for name in ["lists", "sites", "regions", "pacific"]:
            if name == "pacific":
                z = x[x.study == "pacific"].copy()
            else:
                z = x.copy()
            n = z.groupby("year").size()
            assert n.nunique() == 1
            if name == "sites":
                weights = z.sites / z.groupby("year").sites.transform("sum")
            elif name == "lists":
                weights = 1.0 / n.iloc[0] + np.zeros(len(z))
            else:
                weights = (
                    1.0
                    / z.groupby(["year", "region"]).sites.transform("size")
                    / z.region.nunique()
                )
            metrics = {
                k: float(np.sum(z[k] * weights) / len(n))
                for k in ("rmse", "mae", "bias", "mse")
                if k in z
            }
            data.append(
                dict(
                    population=name,
                    model=model,
                    endpoint=e,
                    **metrics,
                    site_years=int(z.sites.sum()),
                    records=int(z.records.sum()),
                    years=len(n),
                )
            )
    return pd.DataFrame(data)


def region_values(points, labels=COHORTS):
    assert points.shape[0] == len(labels)
    return np.stack(
        [
            np.mean([points[i] for i, (_, r) in enumerate(labels) if r == area], axis=0)
            for area in dict.fromkeys([r for g, r in labels])
        ]
    )


def common(points, replicas, labels, kind):
    assert points.shape[:2] == replicas.shape[:2] and points.shape[0] == len(labels)
    w = mix(labels, kind)
    region = region_values(points, labels)
    return np.tensordot(w, points, axes=1), np.tensordot(w, replicas, axes=1), region


def interval_table(point, sim, keys, family):
    assert point.shape == (9, len(keys))
    u = combine(point, sim, seed=SEED + 90)
    rows = []
    for name, b in u.items():
        tab = pd.DataFrame(keys, columns=["baseline", "model", "endpoint"])
        tab["mode"] = name
        tab["family"] = family
        tab["replicates"] = len(b)
        for key, arr in intervals(point, b).items():
            tab[key] = arr
        if name == "combined":
            tab["flip_p"], tab["flip_max_p"] = signflip(point)
        rows.append(tab)
    return pd.concat(rows, ignore_index=True)


def report(points, draws):
    cols = CORE + DAILY + TERMS
    indices = [cols.index(k) for k in HELD]
    sub = np.flatnonzero([g == "pacific" for g, r in COHORTS])
    block = points[sub][:, :, indices]
    tab = interval_table(
        block.mean(0), draws[sub][:, :, :, indices].mean(0), HELD, "pacific"
    )
    hed = tab[tab["mode"] == "combined"]
    decisions = {}
    for j, label in enumerate(MEANS):
        both = np.all(block[:, :, j * 2 : j * 2 + 2].mean(1) > 0, axis=1)
        low = hed[hed.endpoint == label].sim_low.min()
        decisions[label] = dict(
            positive_in_both=int(both.sum()),
            minimum_lower=float(low),
            passed=bool(both.sum() >= 3 and low > 0),
        )
    estimates, sims, by_region = common(points, draws, COHORTS, "regions")
    results = [tab]
    for kk, f in ((CORE, "windows"), (DAILY, "daily"), (TERMS, "products")):
        idx = [cols.index(k) for k in kk]
        t = interval_table(estimates[:, idx], sims[:, :, idx], kk, f)
        t["positive_regions"] = np.tile((by_region[:, :, idx].mean(1) > 1e-8).sum(0), 3)
        results.append(t)
    alltests = pd.concat(results, ignore_index=True)
    horizons = []
    daily = alltests[alltests.family == "daily"].copy()
    daily["lead"] = daily.endpoint.str[1:].astype(int)
    for (mode, arm), data in daily.groupby(["mode", "model"]):
        ok = (
            ((data.sim_low > 0) & (data.positive >= 6))
            .groupby(data.lead)
            .all()
            .sort_index()
        )
        p = prefix(ok.values)
        horizons.append(
            dict(
                mode=mode,
                model=arm,
                horizon=p,
                later=",".join(str(i) for i in ok[ok].index if i > p),
            )
        )
    sensitivity = []
    for label, scope in [
        ("regions", "all"),
        ("lists", "all"),
        ("pacific", "all"),
        *((k, "omit") for k in AREAS),
    ]:
        t = pd.DataFrame(CORE, columns=["baseline", "model", "endpoint"])
        t["population"] = label
        t["inclusion"] = scope
        t["gain"] = np.tensordot(
            mix(COHORTS, label), points[:, :, : len(CORE)], axes=1
        ).mean(0)
        sensitivity.append(t)
    return (
        alltests,
        pd.DataFrame(horizons),
        pd.concat(sensitivity, ignore_index=True),
        decisions,
    )
