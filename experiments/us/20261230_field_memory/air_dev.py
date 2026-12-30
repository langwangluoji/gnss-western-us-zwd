"""Retrospective air-field four-cell diagnostic. Read design before scores."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
AIR = HERE / "air"
RAW = HERE.parents[2] / "artifacts/field_memory/air"
DESIGN = AIR / "dev_design.json"
CELLS = ("C", "10", "11", "20", "21")
COLS = ["sse_" + k for k in CELLS]
SCALES = {"temperature": 1.0, "ozone": 1000.0}
UNITS = {"temperature": "degC", "ozone": "ppb"}
ISSUES = np.arange(336, 8759 - 6)


def verify_inputs(config, public):
    for name, expected in config["sha256"].items():
        if name.endswith(".npz"):
            if public:
                continue
            if name not in {f"{d}_{y}.npz" for d in SCALES for y in (2016, 2017, 2018)}:
                raise ValueError("Out of scope cache")
            path = RAW / name
        else:
            path = AIR / name
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Inspect changed input {name} before use")


def dates(y):
    if y not in (2016, 2017, 2018):
        raise ValueError("Only development years")
    return pd.date_range(f"{y}-01-01 01:00", f"{y}-12-31 23:00", freq="h")


def clock(y):
    utc = dates(y)
    return (utc.month.to_numpy() - 1) * 24 + utc.hour.to_numpy()


def read_sites(domain, y, sites, role):
    dates_y = dates(y)
    if domain not in SCALES or (role != "train" and (role != "dev" or y != 2018)):
        raise ValueError("Only training references and 2018 development targets")
    if not sites.role.eq(role).all() or (role == "train" and not sites.reference.all()):
        raise ValueError("Role mismatch")
    if sites.review_group.duplicated().any():
        raise ValueError("Repeated site group")
    with np.load(RAW / f"{domain}_{y}.npz", allow_pickle=False) as z:
        if str(z["unit"]) != (
            "ppm" if domain == "ozone" else "degC"
        ) or not np.array_equal(z["end_utc"], dates_y.values):
            raise ValueError("Unexpected archive")
        ix = pd.Index(z["site"]).get_indexer(sites.site)
        values = np.full((len(dates_y), len(ix)), np.nan)
        values[:, ix >= 0] = (
            z["value"][:, ix[ix >= 0]].astype(np.float64) * SCALES[domain]
        )
    return values


def fit_clock(samples):
    """Station-specific means, with hour and whole-station fallbacks."""
    sums = np.zeros((288, samples[0][1].shape[1]))
    counts = np.zeros_like(sums)
    for y, v in samples:
        if y not in (2016, 2017):
            raise ValueError("Development labels excluded from fitting")
        codes = clock(y)
        np.add.at(sums, codes, np.nan_to_num(v, nan=0.0))
        np.add.at(counts, codes, np.isfinite(v))
    if np.any(counts.sum(axis=0) == 0):
        raise ValueError("Reference lacks training support")
    alltime = sums.sum(axis=0) / counts.sum(axis=0)
    hourly = np.tile(alltime, (24, 1))
    hcount = counts.reshape(12, 24, -1).sum(axis=0)
    np.divide(
        sums.reshape(12, 24, -1).sum(axis=0), hcount, out=hourly, where=hcount > 0
    )
    return np.divide(sums, counts, out=np.tile(hourly, (12, 1)), where=counts > 0)


def forecasts(v, base, w, t):
    """No target data. Only the chosen candidate and revealed B update C."""
    j = np.arange(v.shape[1])
    last = np.maximum.accumulate(
        np.where(np.isfinite(v), np.arange(len(v))[:, None], -1), axis=0
    )[t - 2]
    recent = last >= t[:, None] - 336
    tau = np.where(recent, last, t[:, None] - 2)
    dep = v - base
    carry = np.where(recent, dep[tau, j] * np.exp((tau - t[:, None]) / 6.0), 0.0)
    c = ((base[t] + carry) * w).sum(axis=1)
    first = w[0] * (dep[t - 1, 0] * np.exp(-1 / 6) - carry[:, 0])
    second = w[1] * (dep[t - 1, 1] * np.exp(-1 / 6) - carry[:, 1])
    b = w[2] * (dep[t, 2] - carry[:, 2])
    f = np.column_stack((c, c + first, c + first + b, c + second, c + second + b))
    return f, recent.any(axis=1)


def fixed_weights(anchors, target):
    lat, lon = np.radians([target.lat, target.lon])
    la, lo = np.radians(anchors.lat.to_numpy()), np.radians(anchors.lon.to_numpy())
    q = (
        np.sin((lat - la) / 2) ** 2
        + np.cos(lat) * np.cos(la) * np.sin((lon - lo) / 2) ** 2
    )
    dist = 12742 * np.arcsin(np.sqrt(q.clip(0, 1)))
    if np.any(np.diff(dist) < -1e-7):
        raise ValueError("Reference order mismatch")
    w = 1 / np.maximum(1, dist) ** 2
    return w / w.sum()


def get_contrasts(ms):
    _, e10, e11, e20, e21 = np.moveaxis(ms, -1, 0)
    g1, g2 = e10 - e11, e20 - e21
    return {
        "G1": g1,
        "G2": g2,
        "D": g1 - g2,
        "MSE10_minus20": e10 - e20,
        "MSE11_minus21": e11 - e21,
    }


def weekly(domain):
    sites = pd.read_csv(AIR / "splits.csv", dtype={"site": str, "review_group": str})
    support = pd.read_csv(AIR / "splits_support.csv", dtype={"site": str})
    sites = sites[sites.domain == domain].set_index("site", drop=False)
    refs = sites[sites.reference]
    cohort = support[
        (support.domain == domain) & (support.year == 2018) & support.fixed_eligible
    ]
    query = sites.loc[cohort.site]
    if set(refs.review_group) & set(query.review_group) or set(refs.block) & set(
        query.block
    ):
        raise ValueError("Shared reference/target groups or blocks")
    base = fit_clock([(y, read_sites(domain, y, refs, "train")) for y in (2016, 2017)])[
        clock(2018)
    ]
    obs = read_sites(domain, 2018, refs, "train")
    labels = read_sites(domain, 2018, query, "dev")
    for k, q in enumerate(cohort.itertuples()):
        names = q.reference_sites.split("|")
        if len(set(names)) != 16 or not set(names).issubset(refs.index):
            raise ValueError("Unexpected neighbor set")
        idx = refs.index.get_indexer(names)
        w = fixed_weights(refs.loc[names], sites.loc[q.site])
        f, has_c = forecasts(obs[:, idx], base[:, idx], w, ISSUES)
        y = labels[ISSUES, k]
        keep = has_c & np.isfinite(y) & np.isfinite(f).all(axis=1)
        if keep.sum() != q.fixed_triplet:
            raise ValueError(f"Site {q.site} differs from precomputed support")
        f = f[keep]
        sq = (f - y[keep, None]) ** 2
        direct = get_contrasts(sq)["D"]
        identity = -2 * (f[:, 1] - f[:, 3]) * (f[:, 2] - f[:, 1])
        np.testing.assert_allclose(direct, identity, rtol=1e-9, atol=1e-9)
        weeks = (ISSUES[keep] + 1) // (24 * 7)
        for week in np.unique(weeks):
            take = weeks == week
            yield dict(
                domain=domain,
                site=q.site,
                space=q.block,
                week=int(week),
                n=int(take.sum()),
                **dict(zip(COLS, sq[take].sum(axis=0))),
                cross=identity[take].sum(),
                max_identity_error=np.abs(direct[take] - identity[take]).max(),
            )


def intervals(df, days, reps, seed, domain):
    slots = np.unique((ISSUES + 1) // (days * 24))
    ti = np.searchsorted(slots, df.week.to_numpy() // (days // 7))
    members, space = np.unique(df.site, return_inverse=True)
    blocks, group = np.unique(
        df.groupby("site").space.first().reindex(members), return_inverse=True
    )
    data = np.zeros((len(members), len(slots), 6))
    np.add.at(data, (space, ti), df[["n", *COLS]].to_numpy())
    rng = np.random.default_rng(seed + days)
    times = rng.multinomial(len(slots), np.ones(len(slots)) / len(slots), size=reps)
    rng = np.random.default_rng(seed + days + 1000 * (1 + list(SCALES).index(domain)))
    areas = rng.multinomial(len(blocks), np.ones(len(blocks)) / len(blocks), size=reps)[
        :, group
    ]
    sums = np.einsum("rt,ntc->rnc", times, data, optimize=True)
    n = sums[:, :, 0]
    ok = ((n > 0) | (areas == 0)).all(axis=1)
    weighted = np.einsum(
        "rn,rnc->rc", areas, sums[:, :, 1:] / np.maximum(n[:, :, None], 1)
    )
    means = (weighted / areas.sum(axis=1, keepdims=True))[ok]
    return {
        "draws": len(means),
        "rejected": int((~ok).sum()),
        "occupied_cells": len(set(zip(df.space, ti))),
        "calendar_bins": len(slots),
        "percentiles": {
            k: np.quantile(v, [0.025, 0.975]).tolist()
            for k, v in get_contrasts(means).items()
        },
    }


def aggregate(domain, df, config):
    frames = df.groupby(["site", "space"])[["n", *COLS, "cross"]].sum()
    ms = frames[COLS].to_numpy() / frames["n"].to_numpy()[:, None]
    d = get_contrasts(ms)["D"]
    np.testing.assert_allclose(d, frames.cross / frames.n, atol=1e-9, rtol=1e-9)
    spaces = frames.index.get_level_values("space")
    loo = {s: float(d[spaces != s].mean()) for s in sorted(set(spaces))}
    return dict(
        units=UNITS[domain],
        sites=len(d),
        blocks=len(loo),
        hours=int(df.n.sum()),
        station_mean_mse=dict(zip(CELLS, ms.mean(axis=0))),
        station_mean_rmse=dict(zip(CELLS, np.sqrt(ms).mean(axis=0))),
        contrasts=get_contrasts(ms.mean(axis=0)),
        max_identity_error=float(df.max_identity_error.max()),
        omit_block_D=loo,
        intervals={
            str(w): intervals(
                df, w, config["bootstrap_draws"], config["bootstrap_seed"], domain
            )
            for w in (14, 7, 28)
        },
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--public", action="store_true")
    args = p.parse_args()
    config = json.loads(DESIGN.read_bytes())
    verify_inputs(config, args.public)
    table = AIR / "dev_blocks.csv"
    out = AIR / "dev_summary.json"
    if not args.public:
        pd.DataFrame([r for d in SCALES for r in weekly(d)]).to_csv(
            table, index=False, lineterminator="\n"
        )
    df = pd.read_csv(table, dtype={"site": str}, float_precision="round_trip")
    scores = {d: aggregate(d, df[df.domain == d], config) for d in SCALES}
    for d, r in scores.items():
        print(
            d, r["hours"], r["station_mean_rmse"], r["contrasts"], r["intervals"]["14"]
        )
    if args.public:
        prior = json.loads(out.read_bytes())
        for d in scores:
            for k in ("sites", "blocks", "hours", "units"):
                assert prior[d][k] == scores[d][k]
            for k in (
                "station_mean_mse",
                "station_mean_rmse",
                "contrasts",
                "omit_block_D",
            ):
                for name, v in prior[d][k].items():
                    np.testing.assert_allclose(
                        v, scores[d][k][name], atol=1e-10, rtol=1e-10
                    )
            for width, item in prior[d]["intervals"].items():
                for name, ends in item["percentiles"].items():
                    np.testing.assert_allclose(
                        ends,
                        scores[d]["intervals"][width]["percentiles"][name],
                        atol=1e-10,
                        rtol=1e-10,
                    )
    else:
        out.write_text(
            json.dumps(scores, indent=2, sort_keys=True) + "\n",
            encoding="utf8",
            newline="\n",
        )


if __name__ == "__main__":
    main()
