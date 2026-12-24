"""Pre-declared primary, secondary and lead families. Paired calendar resampling."""

import argparse
import time

import numpy as np
import pandas as pd

from transfer_setup import YEARS, REGIONS, SEED
from transfer_scores import TestPanel, chosen, SHORTS, EVIDENCE, selection
from casework import Frame
from intervals import REPS, blocks, combine, intervals, prefix, signflip
from verification import ENDPOINTS, LEADS, save_table
from spec import PRIMARY
from resampling import Sampler, station_stat
from daily import dump

TEST = ("season", "gru", "D31-90")


def definitions():
    k = chosen()
    best = "near_" + selection()["near"][1]
    extended = [(b, k) for b in ("anchor", "project_early", "season", "split", "gru")]
    extended += [(b, "gru") for b in ("harmonic", "twelve", "gru_history", "gru_zero")]
    extended += [
        ("long_gru_recent", "long_gru"),
        ("long_gru_today", "long_gru"),
        ("long_gru_today", "long_gru_recent"),
        ("season", "split"),
    ]
    short = [
        ("near_" + a, "near_adaptive")
        for a in [
            "fixed",
            "location",
            "aggregate",
            "no_prev",
            "adaptive_daily",
            "adaptive_radial",
        ]
    ]
    short.append(("split", best))
    daily = [
        (b, m)
        for m in ("split", "gru", k)
        for b in (("anchor" if m == k else "season"), "persistence")
    ]
    return {
        "replication": [TEST],
        "secondary": [(a, b, c) for a, b in extended for c in PRIMARY],
        "near": [(a, b, c) for a, b in short for c in SHORTS],
        "daily": [(a, b, c) for a, b in daily for c in LEADS],
    }


def sample(p, contrasts, device, span, daily=False, reps=REPS):
    axes = LEADS if daily else ENDPOINTS
    methods = list(dict.fromkeys(k for a, b, _ in contrasts for k in (a, b)))
    labels = list(dict.fromkeys(k for _, _, k in contrasts))
    ix = [axes.index(k) for k in labels]
    valid = p.keep(daily=daily)[..., ix]
    y = (p.yday if daily else p.yband)[..., ix]
    weights = blocks(p.year, p.n, span, reps)
    sim = Sampler(valid, weights, device=device)
    n = valid.sum(0)
    point = {}
    replicas = {}
    for tag in methods:
        v = p.pred(tag)
        loss = ((v if daily else p.band(v))[..., ix] - y) ** 2
        loss[~valid] = 0.0
        t = (loss.sum(0) / np.maximum(1, n)) ** 0.5
        t[n == 0] = np.nan
        point[tag] = np.nanmean(t, axis=0)
        replicas[tag] = sim.evaluate(loss)
        if tag == methods[0]:
            cpu = station_stat(loss, valid, weights[:4])
            np.testing.assert_allclose(replicas[tag][:4], cpu, rtol=2.0e-6, atol=5.0e-6)
    diff = []
    draws = []
    for a, b, k in contrasts:
        j = labels.index(k)
        diff.append(point[a][j] - point[b][j])
        draws.append(replicas[a][:, j] - replicas[b][:, j])
    return np.array(diff), np.stack(draws, axis=1)


def annual(region, span, daily, options, device):
    outcomes = []
    sims = []
    for yr in YEARS:
        p = TestPanel(Frame(region, "target", yr))
        obs, rep = sample(p, options, device, span, daily)
        outcomes.append(obs)
        sims.append(rep)
    per = np.array(outcomes)
    return per, combine(per, np.stack(sims), seed=SEED + span)


def tabulate(stats, draws, keys, group, span, modes):
    result = []
    for mode in modes:
        raw = intervals(stats, draws[mode])
        tbl = pd.DataFrame(keys, columns=["panel", "baseline", "model", "endpoint"])
        tbl["family"] = group
        tbl["mode"] = mode
        tbl["block"] = span
        tbl["replicates"] = REPS
        for k, v in raw.items():
            tbl[k] = v
        if group == "replication":
            tbl["flip_p"], tbl["flip_max_p"] = signflip(stats)
            for i, yr in enumerate(YEARS):
                tbl[f"y{yr}"] = stats[i]
        result.append(tbl)
    return result


def principal(device):
    rows = []
    west = []
    for span in [90, 30, 120]:
        keys = []
        points = []
        draws = []
        for region in REGIONS:
            point, sample = annual(region, span, False, [TEST], device)
            label = (region + "_target", *TEST)
            if region == "west":
                west += tabulate(
                    point, sample, [label], "within_west", span, ["combined"]
                )
                continue
            keys.append(label)
            points.append(point)
            draws.append(sample)
        both = {k: np.concatenate([d[k] for d in draws], axis=1) for k in draws[0]}
        obs = np.concatenate(points, axis=1)
        modes = ["combined", "within", "years"] if span == 90 else ["combined"]
        rows += tabulate(obs, both, keys, "replication", span, modes)
    data = pd.concat([*rows, *west], ignore_index=True)
    save_table(data, "primary_intervals", EVIDENCE)
    test = data[
        (data.family == "replication")
        & (data.block == 90)
        & (data["mode"] == "combined")
    ]
    assert len(test) == 2 and np.isfinite(test.sim_low).all()
    print(
        test[
            ["panel", "gain", "sim_low", "sim_high", "positive", "flip_max_p"]
        ].to_string(index=False)
    )
    dump(
        dict(
            nine_years=list(YEARS),
            both_lower_positive=bool((test.sim_low > 0).all()),
            regions=test.panel.tolist(),
            baseline="season",
            method="gru",
            outcome="D31-90",
            replicates=REPS,
            block=90,
            seed=SEED,
            simultaneous_critical=float(test.critical.iloc[0]),
        ),
        EVIDENCE / "replication.json",
    )


def secondary(device):
    rows = []
    start = time.monotonic()
    for reg in REGIONS:
        for name, choices in definitions().items():
            if name == "replication":
                continue
            obs, draws = annual(reg, 90, name == "daily", choices, device)
            keys = [(reg + "_target", *item) for item in choices]
            if name == "daily":
                for model in dict.fromkeys(v[1] for v in choices):
                    ids = np.array([v[1] == model for v in choices])
                    assert ids.sum() == 180
                    part = {k: v[:, ids] for k, v in draws.items()}
                    subset = [z for ok, z in zip(ids, keys) if ok]
                    rows += tabulate(
                        obs[:, ids],
                        part,
                        subset,
                        name,
                        90,
                        ["combined", "years", "within"],
                    )
            else:
                rows += tabulate(obs, draws, keys, name, 90, ["combined", "years"])
            print(reg, name, round(time.monotonic() - start, 1), flush=True)
    d = pd.concat(rows, ignore_index=True)
    save_table(d[d.family != "daily"], "secondary_intervals", EVIDENCE)
    byday = d[d.family == "daily"].copy()
    byday["lead"] = byday.endpoint.str[1:].astype(int)
    out = []
    for key, g in byday.groupby(["panel", "model", "mode"]):
        assert len(g) == 180
        g = g.sort_values("lead")
        test = (g.sim_low > 0) & (g.positive >= 6)
        flags = test.groupby(g.lead).all().sort_index()
        start = prefix(flags.to_numpy())
        out.append(
            dict(
                panel=key[0],
                model=key[1],
                mode=key[2],
                horizon=start,
                later_positive=",".join(
                    str(x) for x in flags.index[flags] if x > start
                ),
            )
        )
    save_table(byday, "lead_intervals", EVIDENCE)
    h = pd.DataFrame(out)
    save_table(h, "predictive_horizon", EVIDENCE)
    print(h[h["mode"] == "combined"].to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = p.parse_args()
    if args.device == "cuda":
        import torch

        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
    principal(args.device)
    secondary(args.device)
