"""Paired uncertainty with shared draws across the four regions and all alternatives."""

import argparse
import numpy as np
import pandas as pd
from pacific_frame import REGIONS, SEED, PERIOD, origins
from pacific_issue import Case
from pacific_score import Evaluation, EVIDENCE
from transfer_ci import sample
from intervals import REPS, intervals, prefix
from paired_calendar import describe
from resampling import draw_blocks
from verification import LEADS, ENDPOINTS, save_table
from spec import PRIMARY

TESTS = [(b, "extended", "D31-90") for b in ("regional", "calendar")]
CHECKS = [
    (a, b, e)
    for a, b in [
        ("delayed", "extended"),
        ("persistence", "extended"),
        ("calendar", "regional"),
        ("calendar", "early"),
        ("season", "calendar"),
        ("twelve", "calendar"),
        ("calendar", "remote"),
        ("regional", "half"),
        ("regional", "twice"),
        ("season", "split"),
        ("season", "gru"),
    ]
    for e in PRIMARY
]
DAYS = [(a, "extended", d) for a in ("calendar", "persistence") for d in LEADS]


def timeline(reps):
    """Fixed draw across all regions. Blocks may cross the January boundary."""
    stops = np.cumsum([0, *[len(origins(i)) for i in PERIOD]])
    w = draw_blocks(int(stops[-1]), 90, reps, np.random.default_rng(SEED + 51))
    return [w[:, i:j] for i, j in zip(stops, stops[1:])]


def contiguous_one(p, weights, options):
    """Macro losses on a calendar year within multi-year draws. The year has its sampled mass."""
    endpoint = options[0][2]
    assert all(e == endpoint for _, _, e in options)
    k = ENDPOINTS.index(endpoint)
    keep = p.keep()[..., k]
    w = np.asarray(weights, dtype=float)
    n = w @ keep.astype(float)
    assert np.isfinite(n).all()
    scores = {}
    for name in dict.fromkeys(m for a, b, _ in options for m in (a, b)):
        loss = (p.band(p.pred(name))[..., k] - p.yband[..., k]) ** 2
        u = w @ np.where(keep, loss, 0.0)
        t = np.sqrt(u / np.maximum(n, 1))
        scores[name] = t.sum(1) / np.maximum((n > 0).sum(1), 1)
    weight = w.sum(1) / p.n
    weight[(n > 0).sum(1) == 0] = 0
    effect = np.stack([scores[a] - scores[b] for a, b, _ in options], axis=1)
    return weight[:, None], effect


def series(options, device, daily=False, continuous=False, reps=REPS):
    z = []
    draws = []
    connected = []
    if continuous:
        whole = timeline(reps)
    for region in REGIONS:
        points = []
        within = []
        num = np.zeros((reps, len(options)))
        den = np.zeros((reps, 1))
        for j, y in enumerate(PERIOD):
            p = Evaluation(Case(region, y))
            a, b = sample(p, options, device, 90, daily, reps)
            points.append(a)
            within.append(b)
            if continuous:
                w, e = contiguous_one(p, whole[j], options)
                num += w * e
                den += w
        z.append(np.stack(points))
        draws.append(np.stack(within))
        if continuous:
            assert np.all(den > 0.0)
            connected.append(num / den)
        print(region, len(options), "estimates complete", flush=True)
    return np.stack(z), np.stack(draws), np.asarray(connected)


def infer(device):
    z, d, full = series(TESTS, device, continuous=True)
    main = [("equal", *v) for v in TESTS]
    stats = describe(
        z.mean(0), d.mean(0), main, 90, "primary", ("combined", "years", "within"), True
    )
    stats["positive_regions"] = np.tile((z.mean(1) > 0).sum(0), 3)
    entire = pd.DataFrame(main, columns=["panel", "baseline", "model", "endpoint"])
    for k, v in intervals(z.mean(0), full.mean(0)).items():
        entire[k] = v
    entire = entire.assign(
        mode="continuous",
        block=90,
        replicates=REPS,
        family="primary",
        positive_regions=(z.mean(1) > 0).sum(0),
    )
    keys = [(r, *v) for r in REGIONS for v in TESTS]
    regions = describe(
        np.concatenate(z, axis=1),
        np.concatenate(d, axis=2),
        keys,
        90,
        "territories",
        ("combined", "years"),
        True,
    )
    out = pd.concat([stats, entire, regions], ignore_index=True)
    save_table(out, "primary_intervals", EVIDENCE)
    print(
        stats.iloc[:2][
            ["baseline", "model", "gain", "sim_low", "sim_high", "positive_regions"]
        ],
        flush=True,
    )
    z, d, _ = series(CHECKS, device)
    s = describe(
        z.mean(0),
        d.mean(0),
        [("equal", *v) for v in CHECKS],
        90,
        "diagnostic",
        ("combined", "years"),
    )
    save_table(s, "secondary_intervals", EVIDENCE)
    z, d, _ = series(DAYS, device, daily=True)
    rows = []
    desc = []
    for reg, pt, dt in [*zip(REGIONS, z, d), ("equal", z.mean(0), d.mean(0))]:
        q = describe(pt, dt, [(reg, *v) for v in DAYS], 90, "lead", ("combined",))
        q["lead"] = q.endpoint.str[1:].astype(int)
        ok = ((q.sim_low > 0) & (q.positive >= 6)).groupby(q.lead).all().sort_index()
        last = prefix(ok.to_numpy())
        rows.append(q)
        desc.append(
            dict(
                panel=reg,
                model="extended",
                horizon=last,
                later=",".join(str(i) for i in ok.index[ok] if i > last),
            )
        )
    save_table(pd.concat(rows, ignore_index=True), "daily_intervals", EVIDENCE)
    save_table(pd.DataFrame(desc), "horizons", EVIDENCE)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    a = p.parse_args()
    if a.device == "cuda":
        import torch

        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
    infer(a.device)
