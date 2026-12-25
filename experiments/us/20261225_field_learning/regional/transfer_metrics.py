"""Paired station-macro comparisons. Labels and predictions are explicit inputs."""

import numpy as np
import pandas as pd

from frames import (
    LOCAL,
    BASE,
    SOUTH,
    REGIONS,
    MEMBERS,
    PUBLIC,
    FIRST,
    context,
    timeline,
    labels,
    digest,
    table,
    positions,
    file_for,
)
from adjust_fields import OUTPUT
from reliability import COMPARISONS, EXPERTS
from domain import STORE
from geostatistics import FILE as WEST
from resampling import Blocks, Macro, BOOT, DRAWS, ENDPOINTS, stats, multiplicities

MAIN = (
    ("111", "kriging"),
    ("full_relative", "111"),
    ("relative_aligned", "full_relative"),
    ("blend", "local"),
    ("blend", "relative_aligned"),
)
OTHER = (
    ("111", "attention"),
    ("111", "wave"),
    ("111", "011"),
    ("111", "101"),
    ("111", "110"),
    ("111", "full_raw"),
    ("continued", "111"),
    ("111", "local"),
    ("111", "wide"),
    ("relative_aligned", "wide"),
    ("relative_aligned", "local"),
    ("relative_aligned", "graph_aligned"),
    ("graph_aligned", "111"),
    ("attention_aligned", "attention"),
    ("attention_aligned", "graph_aligned"),
    ("attention_aligned", "relative_aligned"),
    ("111", "idw"),
    ("local", "kriging"),
    ("wide", "local"),
    ("wide", "kriging"),
    ("wide", "kriging_raw"),
    ("half", "blend"),
    ("half_wide", "half"),
    ("kriging", "kriging_raw"),
    ("idw", "idw_raw"),
    ("scalar", "blend"),
)
SOUTHERN = tuple(
    (a, b)
    for p in ("graph", "relative")
    for a, b in (
        (p + "_aligned", p + "_season"),
        (p + "_aligned", p + "_diurnal"),
        (p + "_season", "111" if p == "graph" else "full_relative"),
        (p + "_diurnal", "111" if p == "graph" else "full_relative"),
    )
)
STATIC = ("idw", "kriging", "idw_raw", "kriging_raw", "local", "wide")


def estimators(r, ts):
    """Use the native relative graph in the west and report it by its original label."""
    west = r == "west"
    fixed = WEST if west else LOCAL / "kriging" / f"{r}.npz"
    with np.load(fixed) as a, np.load(LOCAL / "wide" / f"{r}.npz") as b:
        np.testing.assert_array_equal(b["ts"], ts)
        for key in STATIC:
            packet = b if key == "wide" or (key == "local" and west) else a
            z = packet[key]
            yield key, {0: np.broadcast_to(z[..., None], (*z.shape, 7))}
    if west:
        path = STORE / "predicted"
        keys = [
            "111",
            "full_relative",
            "continued",
            "attention",
            "wave",
            "011",
            "101",
            "110",
            "full_raw",
        ]
    else:
        path = LOCAL / "issued" / r
        fields = pd.read_csv(BASE / "field_index.csv", dtype={"name": str})
        keys = fields[fields.region == r].name.unique()
    for key in keys:
        results = {}
        for m in MEMBERS:
            with np.load(path / f"{key}_{m}.npz") as a:
                if not west:
                    np.testing.assert_array_equal(a["ts"], ts)
                results[m] = a["p"].astype(float)
        yield key, results
    mixed = {k: {} for k in ("half", "blend", *EXPERTS)}
    for m in MEMBERS:
        with np.load(OUTPUT / r / f"{m}.npz") as f:
            np.testing.assert_array_equal(f["ts"], ts)
            for k in mixed:
                mixed[k][m] = f[k]
    yield from mixed.items()


def blocks_for(reg, ts, q, draws=DRAWS):
    """Align calendar clusters across external networks and vary spatial draws independently."""
    if reg == "west":
        return Blocks(ts, q, draws=draws)
    b = Blocks(ts, q, draws=draws, anchor=FIRST)
    proposed = timeline("2022-25")
    # The observed issue grids in a region may drop consecutive days with sparse support.
    b.time = np.unique((proposed // 24 - FIRST // 24) // 14)
    b.t = (ts // 24 - FIRST // 24) // 14
    assert np.array_equal(b.time, np.arange(len(b.time)))
    b.B = multiplicities(len(b.time), draws, np.random.default_rng(BOOT))
    b.A = multiplicities(
        len(b.space), draws, np.random.default_rng(BOOT + 51 + REGIONS.index(reg))
    )
    b.station = b.A[:, b.s]
    return b


def reference_macro(p, y, eligible):
    """An independent computation, without blocking or sufficient statistics."""
    values = []
    for l in range(7):
        z = y[..., l]
        errors = p[..., l] - z
        rmse = []
        for j in np.flatnonzero(eligible[:, l]):
            mask = np.isfinite(z[:, j])
            if mask.any():
                e = errors[mask, j]
                rmse.append(np.linalg.norm(e) / np.sqrt(len(e)))
        values.append(float(np.mean(rmse)))
    return np.r_[values, np.mean(values[1:])]


def tag(name, reg):
    return "full_relative" if reg == "west" and name == "relative_aligned" else name


def effects(r, results):
    keys = tuple(dict.fromkeys(MAIN + OTHER + COMPARISONS + SOUTHERN))
    return {
        a + "-" + b: results[a] - results[b]
        for x, y in keys
        for a, b in [(tag(x, r), tag(y, r))]
        if a in results and b in results and a != b
    }


def contrasts(region, results):
    d = effects(region, results)
    primary = [a + "-" + b for a, b in MAIN]
    gate = [tag(a, region) + "-" + tag(b, region) for a, b in COMPARISONS]
    if region in ("west", "eight"):
        assert len(set(gate)) == 8 and set(gate).issubset(d)
        if region == "eight":
            assert set(primary).issubset(d)
    out = []
    for i, name in enumerate(ENDPOINTS):
        for j, sampling in enumerate(("two_way", "time_only")):
            vals = {k: v[:, j, i] for k, v in d.items()}
            a = stats(vals)
            if i == j == 0 and region in ("west", "eight"):
                groups = [("gate", gate)]
                if region == "eight":
                    groups.append(("transfer", primary))
                for group, which in groups:
                    # Fit the two families separately, retaining all marginal intervals.
                    ci = stats({k: vals[k] for k in which}, which)
                    a = a.merge(
                        ci[["name", "critical", "sim_lo", "sim_hi"]].rename(
                            columns={
                                k: group + "_" + k
                                for k in ("critical", "sim_lo", "sim_hi")
                            }
                        ),
                        on="name",
                        how="left",
                        validate="one_to_one",
                    )
            out.append(a.assign(region=region, endpoint=name, sampling=sampling))
    return pd.concat(out, ignore_index=True)


def score(region, ts, q, y, predictor=estimators, draws=DRAWS):
    b = blocks_for(region, ts, q, draws)
    obs = np.isfinite(y)
    assert y.shape == (len(ts), len(q), 7)
    plan = Macro(b, obs, 120)
    eligible = plan.eligible
    year = ts.astype("datetime64[h]").astype("datetime64[Y]").astype(int) + 1970
    windows = [("all", np.ones(len(ts), bool))] + [
        (str(k), year == k) for k in np.unique(year)
    ]
    coverage = []
    for label, ix in windows:
        n = obs[ix].sum(0) * eligible
        for h in range(7):
            coverage.append(
                dict(
                    region=region,
                    year=label,
                    lead=h,
                    attempted_sites=len(q),
                    sites=int((n[:, h] > 0).sum()),
                    records=int(n[:, h].sum()),
                    issues=int(ix.sum()),
                    blocks=len(b.time),
                    spatial_blocks=len(b.space),
                )
            )
    out = {}
    annual = []
    seeds = []
    for model, variants in predictor(region, ts):
        assert model not in out
        within = []
        for seed, p in variants.items():
            assert p.shape == y.shape and np.isfinite(p).all()
            v = plan.evaluate(p - y)[:, :, 0]
            independent = reference_macro(p, y, eligible)
            np.testing.assert_allclose(
                v[0],
                np.broadcast_to(independent, (2, len(ENDPOINTS))),
                atol=1.0e-8,
                rtol=1.0e-10,
            )
            seeds.append(
                dict(
                    region=region,
                    model=model,
                    seed=seed,
                    **dict(zip(ENDPOINTS, independent)),
                )
            )
            within.append(v)
        out[model] = np.mean(within, axis=0)
        for label, ix in windows:
            if label == "all":
                values = out[model][0, 0]
            else:
                values = np.mean(
                    [
                        reference_macro(p[ix], y[ix], eligible)
                        for p in variants.values()
                    ],
                    0,
                )
            annual.append(
                dict(
                    region=region,
                    model=model,
                    year=label,
                    **dict(zip(ENDPOINTS, values)),
                )
            )
    intervals = contrasts(region, out)
    return (
        out,
        pd.DataFrame(annual),
        pd.DataFrame(seeds),
        pd.DataFrame(coverage),
        intervals,
    )


def aggregate(groups, ordered=REGIONS, key="eight"):
    keys = sorted(set.intersection(*(set(groups[r]) for r in ordered)))
    mean = {k: np.mean([groups[r][k] for r in ordered], axis=0) for k in keys}
    intervals = contrasts(key, mean)
    d = [effects(r, groups[r]) for r in ordered]
    spread = []
    for name in effects(key, mean):
        point = np.array([x[name][0, 0] for x in d])
        for i, label in enumerate(ENDPOINTS):
            v = point[:, i]
            jack = (v.sum() - v) / (len(v) - 1)
            spread.append(
                dict(
                    region=key,
                    name=name,
                    endpoint=label,
                    better=int((v < 0).sum()),
                    n=len(ordered),
                    best=v.min(),
                    worst=v.max(),
                    median=np.median(v),
                    leave_min=jack.min(),
                    leave_max=jack.max(),
                )
            )
    t = intervals[(intervals.sampling == "two_way") & (intervals.endpoint == "now")]
    if key == "eight":
        assert t.transfer_sim_lo.notna().sum() == 5
        assert t.gate_sim_lo.notna().sum() == 8
    return intervals, pd.DataFrame(spread)


def regional():
    from regional_seal import require_record

    receipt = require_record()
    scores = {}
    detail = []
    byseed = []
    support = []
    changes = []
    spread = []
    idx = pd.read_csv(PUBLIC / "target_index.csv").set_index("region")
    for r in REGIONS:
        sample, ix, ids = context(r)
        ts, q = sample["ts"], sample["q"]
        path = file_for(r, "target")
        assert digest(path) == idx.loc[r, "series"]
        with np.load(path) as p:
            np.testing.assert_array_equal(p["names"], positions(r)[1].station)
            assert int(p["start"]) == FIRST
            y = labels(p["z"], ts, FIRST)
        result, years, individual, counts, paired = score(r, ts, q, y)
        scores[r] = result
        detail.append(years)
        byseed.append(individual)
        support.append(counts)
        changes.append(paired)
        print(r, "scored", len(result), int(counts.records.iloc[0]), flush=True)
    years = pd.concat(detail, ignore_index=True)
    panel = [years]
    for regions, label in ((REGIONS, "eight"), (SOUTH, "southern")):
        a, b = aggregate(scores, regions, label)
        changes.append(a)
        spread.append(b)
        sub = years[years.region.isin(regions)].groupby(["model", "year"])
        avg = sub[ENDPOINTS].mean()[sub.size() == len(regions)].reset_index()
        panel.append(avg.assign(region=label))
    for name, rows in (
        ("scores", panel),
        ("by_seed", byseed),
        ("coverage", support),
        ("effects", changes),
        ("region_stability", spread),
    ):
        table(PUBLIC / f"{name}.csv", pd.concat(rows, ignore_index=True))
    print(receipt["record"], "aggregated", flush=True)


def western(sample, y, folder):
    group, years, individual, counts, paired = score(
        "west", sample["ts"], sample["q"], y
    )
    main = pd.read_csv(folder / "means.csv", dtype={"model": str})
    shared = main[main.region == "all"].set_index("model")
    for name in set(group).intersection(shared.index):
        np.testing.assert_allclose(
            group[name][0, 0],
            shared.loc[name, ENDPOINTS].to_numpy(float),
            rtol=0,
            atol=1.0e-7,
        )
    for name, df in (
        ("scores", years),
        ("by_seed", individual),
        ("coverage", counts),
        ("effects", paired),
    ):
        table(folder / f"adapt_{name}.csv", df)
    print("western reference adaptation scored", len(group), flush=True)


if __name__ == "__main__":
    regional()
