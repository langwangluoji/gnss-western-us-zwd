"""Paired inference with clustered forecasts and small numbers of years."""

import argparse
import itertools
import time

import numpy as np
import pandas as pd
from daily import HERE, dump
from spec import PRIMARY, Case, YEARS
from verification import ENDPOINTS, LEADS, Panel, VERIFY, save_table

REPS = 3999
SEED = 20261224
CONTROL = [
    ("season", "split"),
    ("persistence", "split"),
    ("season", "ridge"),
    ("persistence", "ridge"),
    ("aligned", "innovation"),
    ("persistence", "innovation"),
    ("terrain", "free"),
    ("persistence", "free"),
    ("terrain", "terrain_fast"),
    ("persistence", "terrain_fast"),
]
OTHERS = [
    ("season", "innovation"),
    ("season", "aligned"),
    ("fast_only", "split"),
    ("season", "fast_only"),
    ("season", "slow_only"),
    ("linear", "split"),
    ("ridge", "split"),
    ("ridge_daily", "ridge"),
    ("daily", "split"),
    ("radial", "split"),
    ("prior_year", "split"),
    ("support", "split"),
    ("static", "split"),
    ("local", "split"),
    ("noland", "split"),
    ("noclock", "split"),
    ("gru", "split"),
    ("short_only", "split"),
    ("harmonic", "season"),
    ("regional", "split"),
    ("hole_season", "hole"),
    ("aligned_fast", "innovation"),
    ("ngl_linear", "linear"),
    ("season", "ngl_split"),
    ("ngl_split", "split"),
    ("date_matched", "analogue"),
    ("season", "analogue"),
    ("anomaly", "split"),
    ("hold_hour", "split"),
    ("damped", "split"),
    ("fixed", "season"),
    ("season", "ngl_ridge"),
    ("conditional90", "split"),
    ("mlp", "split"),
    ("direct", "split"),
    ("tree", "split"),
    ("attention", "split"),
    ("season", "terrain"),
    ("season", "terrain_fast"),
    ("aligned", "terrain"),
    ("fixed_mix", "terrain"),
    ("split", "terrain_fast"),
    ("free", "terrain_fast"),
]


def draw_blocks(size, length, replicates, rng):
    assert length > 0 and size > 0
    step = np.arange(0, size, length)
    width = np.minimum(length, size - step)
    start = rng.integers(size, size=(replicates, len(width)))
    end = start + width
    inc = np.zeros((replicates, 2 * size + 1), dtype=np.int16)
    j = np.arange(replicates)[:, None]
    np.add.at(inc, (j, start), 1)
    np.add.at(inc, (j, end), -1)
    pair = inc[:, :-1].cumsum(-1).reshape(replicates, 2, size)
    weights = pair.sum(1, dtype="f4")
    assert (weights >= 0).all() and (weights.sum(1) == size).all()
    return weights


def ratio(num, den):
    return np.divide(
        num, den, out=np.full_like(num, np.nan, dtype=float), where=den > 0
    )


def station_stat(loss, valid, weights, root=True):
    """CPU reference, exact double precision, chunked to bound RAM."""
    n, m, k = valid.shape
    keep = valid.reshape(n, -1).astype("f8")
    x = np.where(valid, loss, 0.0).reshape(n, -1).astype("f8")
    parts = []
    for pos in range(0, len(weights), 96):
        w = weights[pos : pos + 96].astype("f8")
        y = ratio(w @ x, w @ keep).reshape(-1, m, k)
        if root:
            y = np.sqrt(y)
        parts.append(np.nanmean(y, axis=1))
    return np.concatenate(parts)


class Sampler:
    """Single panel of paired time weights shared across all alternatives."""

    def __init__(self, mask, weights, device="cpu"):
        self.mask = mask
        self.device = device
        self.weights = weights
        if device == "cuda":
            import torch

            self.t = torch
            assert torch.cuda.is_available()
            torch.backends.cuda.matmul.allow_tf32 = False
            self.w = torch.from_numpy(weights).to(device)
            m = torch.from_numpy(mask.astype("f4").reshape(len(mask), -1)).to(device)
            self.count = self.w @ m

    def evaluate(self, loss, root=True):
        if self.device == "cpu":
            return station_stat(loss, self.mask, self.weights, root)
        t = self.t
        n, m, k = loss.shape
        with t.inference_mode():
            x = t.from_numpy(
                np.where(self.mask, loss, 0.0).reshape(n, -1).astype("f4")
            ).to(self.device)
            # Counts are exact for this range. Accumulate the station average in float64.
            parts = []
            for j in range(0, len(self.w), 384):
                p = (self.w[j : j + 384] @ x) / self.count[j : j + 384]
                if root:
                    p.sqrt_()
                parts.append(t.nanmean(p.reshape(-1, m, k), dim=1, dtype=t.float64))
            return t.cat(parts).cpu().numpy()


def year_samples(point, draws, seed=SEED):
    """Input year x replicate x feature. Balance the outer year draws."""
    n, b = draws.shape[:2]
    assert point.shape == (n, *draws.shape[2:])
    rng = np.random.default_rng(seed)
    layout = rng.permutation(np.repeat(np.arange(n), b)).reshape(b, n)
    outer = np.zeros((b, *draws.shape[2:]), dtype="f8")
    for yi in range(n):
        rows = np.nonzero(layout == yi)[0]
        assert len(rows) == b
        np.add.at(outer, rows, draws[yi, rng.permutation(b)] / n)
    options = np.asarray(list(itertools.product(range(n), repeat=n)))
    yr_only = point[options].mean(axis=1)
    return dict(combined=outer, within=draws.mean(0), years=yr_only)


def simultaneous(point, draws):
    sd = draws.std(axis=0, ddof=1)
    assert np.isfinite(point).all() and np.isfinite(sd).all()
    scale = np.where(sd > 1.0e-10, sd, 1.0)
    gap = abs(draws - point) / scale
    a = np.quantile(gap.reshape(len(gap), -1).max(1), 0.95)
    return np.stack([point - a * sd, point + a * sd]), a


def paired(panel, contrasts, lengths, reps, device, daily=False):
    valid = panel.keep(daily=daily)
    methods = list(dict.fromkeys(k for pair in contrasts for k in pair))
    weights = [
        draw_blocks(
            panel.n, span, reps, np.random.default_rng(SEED + panel.year * 1000 + span)
        )
        for span in lengths
    ]
    n, m, k = valid.shape
    truth = panel.yday if daily else panel.yband
    # Smaller panels are fast on CPU. GPU checks use exactly the same draws.
    sampler = Sampler(valid, np.concatenate(weights), device=device)
    masks = valid.sum(0)
    exact = {}
    samples = {}
    for name in methods:
        p = panel.pred(name)
        if not daily:
            p = panel.band(p)
        loss = np.square(np.where(valid, p - truth, 0.0), dtype="f8")
        exact[name] = np.nanmean(np.sqrt(ratio(loss.sum(0), masks)), axis=0)
        samples[name] = sampler.evaluate(loss)
        if name in ("season", "split"):
            v = station_stat(loss, valid, weights[0][:8])
            np.testing.assert_allclose(v, samples[name][:8], rtol=3e-6, atol=1e-5)
    a = np.stack([exact[x] - exact[y] for x, y in contrasts])
    b = np.stack([samples[x] - samples[y] for x, y in contrasts], 1)
    return a, b.reshape(len(lengths), reps, len(contrasts), k)


def entries(region, contrasts, ep, points, values, years, length, mode, daily):
    center = points.mean(0)
    ci = np.quantile(values, [0.025, 0.975], axis=0)
    std = values.std(axis=0, ddof=1)
    lower = np.full_like(center, np.nan)
    upper = np.full_like(center, np.nan)
    critical = np.full_like(center, np.nan)
    if daily:
        for j in range(0, len(contrasts), 2):
            sl = slice(j, j + 2)
            bounds, a = simultaneous(center[sl], values[:, sl, :])
            lower[sl], upper[sl] = bounds
            critical[sl] = a
    else:
        ix = [ep.index(k) for k in PRIMARY]
        for j in range(len(contrasts)):
            bounds, a = simultaneous(center[j, ix], values[:, j, ix])
            lower[j, ix], upper[j, ix] = bounds
            critical[j, ix] = a
    records = []
    for j, (base, model) in enumerate(contrasts):
        key = dict(
            region=region,
            baseline=base,
            model=model,
            block=length,
            mode=mode,
            replicates=len(values),
        )
        for l0, k in enumerate(ep):
            a = points[:, j, l0]
            vals = {f"y{yr}": float(x) for yr, x in zip(years, a)}
            loo = (a.sum() - a) / (len(a) - 1)
            records.append(
                dict(
                    **key,
                    endpoint=k,
                    gain=center[j, l0],
                    lower=ci[0, j, l0],
                    upper=ci[1, j, l0],
                    simultaneous_low=lower[j, l0],
                    simultaneous_high=upper[j, l0],
                    critical=critical[j, l0],
                    sd=std[j, l0],
                    wins=int((a > 0).sum()),
                    omit_min=loo.min(),
                    omit_max=loo.max(),
                    **vals,
                )
            )
    return pd.DataFrame(records)


def analyze(region, device, reps, daily=False):
    t = time.monotonic()
    lengths = [90, 30, 120] if region == "original" else [90]
    ep = LEADS if daily else ENDPOINTS
    panels = [Panel(Case(region, y)) for y in YEARS]
    available = set.intersection(*(set(p.methods) for p in panels))
    contrasts = [
        c for c in (CONTROL if daily else CONTROL + OTHERS) if set(c) <= available
    ]
    if region == "balloon":
        contrasts = [
            c
            for c in contrasts
            if c in CONTROL + OTHERS[:6] + OTHERS[-6:] + [("hole_season", "hole")]
        ]
    parts = []
    for p in panels:
        parts.append(paired(p, contrasts, lengths, reps, device, daily=daily))
        print("pair", region, daily, p.year, round(time.monotonic() - t, 1), flush=True)
    points, draws = [np.stack(u) for u in zip(*parts)]
    assert np.isfinite(points).all() and np.isfinite(draws).all()
    results = []
    for i, span in enumerate(lengths):
        options = year_samples(points, draws[:, i], seed=SEED + span)
        for mode, values in options.items():
            if mode != "combined" and i > 0:
                continue
            results.append(
                entries(region, contrasts, ep, points, values, YEARS, span, mode, daily)
            )
    return pd.concat(results, ignore_index=True)


def horizon(df):
    rows = []
    for (name, block, mode), d in df.groupby(["model", "block", "mode"]):
        a = d.pivot(
            index="endpoint", columns="baseline", values="simultaneous_low"
        ).loc[list(LEADS)]
        assert a.shape == (90, 2) and a.notna().all().all()
        y = d.set_index(["endpoint", "baseline"])[[f"y{j}" for j in YEARS]]
        wins = (y > 0).groupby(level=0).all().sum(axis=1).loc[list(LEADS)].values
        ok = (a > 0).all(axis=1).values & (wins >= 3)
        lead = int(np.cumprod(ok).sum())
        rows.append(
            dict(
                model=name,
                block=int(block),
                mode=mode,
                first_uninterrupted=lead,
                later_positive=[
                    int(i + 1) for i in np.flatnonzero(ok) if (i + 1) > lead
                ],
            )
        )
    return rows


def main(device, reps):
    tables = []
    for region in ("original", "additional", "balloon"):
        tables.append(analyze(region, device, reps))
    a = pd.concat(tables, ignore_index=True)
    b = analyze("original", device, reps, True)
    for d, name in [(a, "block_windows"), (b, "block_daily")]:
        save_table(d, name + "_all", VERIFY)
        save_table(d.query("mode=='combined' and block==90"), name)
        if d is a:
            save_table(
                d.query("region=='original' and model=='split' and baseline=='season'"),
                "sensitivity_blocks",
            )
    dump(
        dict(random_seed=SEED, replicates=reps, device=device, horizons=horizon(b)),
        HERE / "evidence/horizon.json",
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = arg.parse_args()
    from freeze import require_seal

    require_seal()
    main(args.device, REPS)
