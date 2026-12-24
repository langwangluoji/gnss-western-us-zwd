"""Common territory-year-issue resampling for predeclared contrasts."""

import argparse
import numpy as np
import pandas as pd

from archive_design import DOMAINS, SEED, YEARS, dump
from issue_set import Trial
from score_calendar import Evaluation, EVIDENCE
from intervals import combine, intervals, signflip, REPS, prefix
from transfer_ci import sample
from verification import LEADS, save_table
from spec import PRIMARY

TESTS = (("season", "calendar", "D31-90"), ("calendar", "dynamic", "D31-90"))


def other_tests():
    pairs = [(k, "calendar") for k in ("season", "twelve", "harmonic")]
    pairs.extend(
        [
            (k, "dynamic")
            for k in (
                "season",
                "calendar",
                "early",
                "split",
                "gru",
                "project_early",
                "persistence",
                "fixed",
                "regional",
                "local",
                "previous",
                "history",
                "no_early",
            )
        ]
    )
    ablations = [
        ("unfilled", "common"),
        ("common", "fixed_range"),
        ("fixed_range", "adaptive_range"),
        ("no_lapse", "adaptive_range"),
        ("equal_years", "adaptive_range"),
        ("recent_years", "adaptive_range"),
        ("adaptive_range", "trend"),
        ("season", "gru"),
        ("season", "split"),
    ]
    return [(a, b, k) for a, b in pairs for k in PRIMARY] + [
        (a, b, "D31-90") for a, b in ablations
    ]


def daily_tests():
    return [
        (base, name, k)
        for name, cal in [("dynamic", "calendar"), ("split", "season")]
        for base in (cal, "persistence")
        for k in LEADS
    ]


def sequence(contrasts, device, span, daily=False, reps=REPS):
    point = []
    within = []
    for reg in DOMAINS:
        observations = []
        draws = []
        for year in YEARS:
            f = Evaluation(Trial(reg, year))
            p, d = sample(f, contrasts, device, span, daily, reps)
            observations.append(p)
            draws.append(d)
        point.append(np.stack(observations))
        within.append(np.stack(draws))
        print("paired", len(contrasts), reg, span, flush=True)
    return np.stack(point), np.stack(within)


def describe(obs, draws, keys, span, family, modes=("combined",), flip=False):
    assert obs.ndim == 2 and obs.shape[1] == len(keys) and draws.shape[0] == len(obs)
    vals = combine(obs, draws, seed=SEED + span)
    out = []
    for mode in modes:
        z = pd.DataFrame(keys, columns=["panel", "baseline", "model", "endpoint"])
        z["family"] = family
        z["mode"] = mode
        z["block"] = span
        z["replicates"] = draws.shape[1]
        for name, value in intervals(obs, vals[mode]).items():
            z[name] = value
        if flip:
            z["flip_p"], z["flip_max_p"] = signflip(obs)
            for j, y in enumerate(YEARS):
                z[f"y{y}"] = obs[j]
        out.append(z)
    return pd.concat(out, ignore_index=True)


def make_primary(obs, within, span):
    assert obs.shape == (len(DOMAINS), len(YEARS), len(TESTS))
    keys = [("equal", *item) for item in TESTS]
    modes = ("combined", "within", "years") if span == 90 else ("combined",)
    a = describe(obs.mean(0), within.mean(0), keys, span, "primary", modes, True)
    a["regions_positive"] = np.tile((obs.mean(1) > 0.0).sum(0), len(modes))
    separate = [(r, *item) for r in DOMAINS for item in TESTS]
    b = describe(
        np.concatenate(obs, axis=1),
        np.concatenate(within, axis=2),
        separate,
        span,
        "regions",
        modes,
        True,
    )
    return pd.concat([a, b], ignore_index=True)


def primary(device):
    rows = []
    for span in (90, 30, 120):
        z, d = sequence(TESTS, device, span)
        rows.append(make_primary(z, d, span))
    table = pd.concat(rows, ignore_index=True)
    save_table(table, "primary_intervals", EVIDENCE)
    main = table[
        (table.block == 90) & (table["mode"] == "combined") & (table.panel == "equal")
    ]
    assert len(main) == 2
    accepted = (main.sim_low > 0) & (main.regions_positive >= 3)
    record = dict(
        years=YEARS,
        block=90,
        replicates=REPS,
        models=main.model.tolist(),
        broad_gain=dict(zip(main.model, accepted.to_list())),
        support="Equal-weight territory means of paired year means of station RMSE. Positive differences favor the second method.",
    )
    dump(record, EVIDENCE / "primary.json")
    print(
        main[
            [
                "model",
                "gain",
                "sim_low",
                "sim_high",
                "regions_positive",
                "positive",
                "flip_max_p",
            ]
        ].to_string(index=False)
    )
    print(record, flush=True)


def secondary(device):
    tests = other_tests()
    z, d = sequence(tests, device, 90)
    out = describe(
        z.mean(0),
        d.mean(0),
        [("equal", *item) for item in tests],
        90,
        "secondary",
        ("combined", "years"),
    )
    save_table(out, "secondary_intervals", EVIDENCE)
    tests = daily_tests()
    z, d = sequence(tests, device, 90, True)
    daily = []
    for r, pt, dt in [*zip(DOMAINS, z, d), ("equal", z.mean(0), d.mean(0))]:
        for name in ("dynamic", "split"):
            ix = np.array([v[1] == name for v in tests])
            keys = [(r, *v) for v in tests if v[1] == name]
            assert ix.sum() == 180
            daily.append(
                describe(
                    pt[:, ix], dt[:, :, ix], keys, 90, "daily", ("combined", "years")
                )
            )
    vals = pd.concat(daily, ignore_index=True)
    vals["lead"] = vals.endpoint.str[1:].astype(int)
    h = []
    for (reg, model, mode), v in vals.groupby(["panel", "model", "mode"]):
        ok = (v.sim_low > 0.0) & (v.positive >= 6)
        flags = ok.groupby(v.lead).all().sort_index()
        n = prefix(flags)
        h.append(
            dict(
                panel=reg,
                model=model,
                mode=mode,
                horizon=n,
                later_positive=",".join(str(i) for i in flags.index[flags] if i > n),
            )
        )
    save_table(vals, "daily_intervals", EVIDENCE)
    save_table(pd.DataFrame(h), "horizons", EVIDENCE)
    print(pd.DataFrame(h).query("mode=='combined'").to_string(index=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    a = p.parse_args()
    if a.device == "cuda":
        import torch

        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
    primary(a.device)
    secondary(a.device)
