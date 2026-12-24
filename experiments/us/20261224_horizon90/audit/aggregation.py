"""An exact decomposition and a start-by-averaging-length analysis of frozen forecasts."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from diagnostics import weighted
from spec import BANDS, YEARS, Case
from verification import Panel, save_table, TABLES, ENDPOINTS
from resampling import (
    REPS,
    SEED,
    Sampler,
    draw_blocks,
    ratio,
    simultaneous,
    year_samples,
)

LENGTHS = (1, 7, 30, 60, 90)
STARTS = [(k, t) for k in LENGTHS for t in range(1, 92 - k)]
MODELS = ("season", "persistence", "split", "gru")


def decompose(residual, correction, k, valid):
    n = residual.shape[-1]
    assert n > k > 0 and correction.shape == residual.shape

    def avg(x):
        return weighted(x, valid)

    r = residual[..., :k].mean(-1)
    q = residual[..., k:].mean(-1)
    a = correction[..., :k].mean(-1)
    b = correction[..., k:].mean(-1)
    # Terms have units of mm^2. Every term is an average of paired cases.
    u = k / n
    v = 1 - u
    early = avg(a * (2 * r - a))
    late = avg(b * (2 * q - b))
    ecov = avg(a * q)
    lcov = avg(b * r)
    interaction = avg(a * b)
    total = avg(residual.mean(-1) ** 2 - (residual - correction).mean(-1) ** 2)
    gain_early = avg(residual.mean(-1) ** 2 - (residual.mean(-1) - u * a) ** 2)
    gain_late = avg(residual.mean(-1) ** 2 - (residual.mean(-1) - v * b) ** 2)
    evar = avg(a * a)
    qvar = avg(q * q)
    np.testing.assert_allclose(
        gain_early, u * u * early + 2 * u * v * ecov, atol=1.0e-9
    )
    np.testing.assert_allclose(gain_late, v * v * late + 2 * u * v * lcov, atol=1.0e-9)
    np.testing.assert_allclose(
        total, gain_early + gain_late - 2 * u * v * interaction, atol=1.0e-9
    )
    return dict(
        k=k,
        n=n,
        sites=int(valid.any(0).sum()),
        records=int(valid.sum()),
        base=avg(residual.mean(-1) ** 2),
        mse=avg((residual - correction).mean(-1) ** 2),
        total=total,
        early=early,
        late=late,
        early_scaled=u * u * early,
        lagged_product=ecov,
        early_var=evar,
        late_residual=qvar,
        early_cross=2 * u * v * ecov,
        late_scaled=v * v * late,
        late_cross=2 * u * v * lcov,
        interaction=-2 * u * v * interaction,
        early_only=gain_early,
        late_only=gain_late,
        after_early=total - gain_early,
    )


def identity():
    rows = []
    for reg in ("original", "additional", "balloon"):
        for yr in YEARS:
            p = Panel(Case(reg, yr))
            c = p.pred("season").astype(float)
            e = p.yday - c
            for name in ("split", "gru", "ridge"):
                d = p.pred(name).astype(float) - c
                for k, n in ((3, 30), (7, 30), (3, 90), (7, 90), (30, 90)):
                    mask = p.keep(mode="complete")[:, :, ENDPOINTS.index(f"D1-{n}")]
                    if not mask.any():
                        continue
                    a = decompose(e[:, :, :n], d[:, :, :n], k, mask)
                    rows.append(dict(region=reg, year=yr, model=name, **a))
    df = pd.DataFrame(rows)
    save_table(df, "aggregation_years", HERE)
    cols = ["region", "model", "k", "n"]
    d = (
        df.groupby(cols)
        .mean(numeric_only=True)
        .drop(columns=["year", "sites", "records"])
    )
    d["years"] = df.groupby(cols).year.nunique()
    d["records"] = df.groupby(cols).records.sum()
    d["site_years"] = df.groupby(cols).sites.sum()
    d["lag_slope"] = d.lagged_product / d.early_var
    d["lag_alignment"] = d.lagged_product / np.sqrt(d.early_var * d.late_residual)
    save_table(d.reset_index(), "aggregation", HERE)
    print(
        d.loc["original"][
            [
                "total",
                "early_scaled",
                "early_cross",
                "late_scaled",
                "late_cross",
                "interaction",
            ]
        ]
        .round(4)
        .to_string()
    )


def prefix(v):
    return np.concatenate(
        [np.zeros((*v.shape[:2], 1)), np.cumsum(v, -1, dtype="f8")], axis=-1
    )


def all_trailing(pref, k):
    return pref[..., k:] - pref[..., :-k]


def advance(panel, device, reps=REPS):
    w = draw_blocks(
        panel.n, 90, reps, np.random.default_rng(SEED + panel.year * 1000 + 90)
    )
    count = prefix(panel.valid)
    pref = {
        name: prefix(np.where(panel.valid, panel.pred(name) - panel.yday, 0.0))
        for name in MODELS
    }
    point, boots, coverage = [], [], []
    for k in LENGTHS:
        n = all_trailing(count, k)
        ok = n * 5 >= 4 * k
        ok &= (panel.nobs >= 180)[None, :, None] & (ok.sum(0) >= 30)[None]
        nsite = ok.sum(0)
        cover = np.stack([(nsite > 0).sum(0), nsite.sum(0)])
        sampler = Sampler(ok, w, device)
        est = []
        samples = []
        for name in MODELS:
            e = all_trailing(pref[name], k) / np.maximum(n, 1)
            loss = np.where(ok, e * e, 0.0)
            est.append(np.nanmean(np.sqrt(ratio(loss.sum(0), nsite)), axis=0))
            samples.append(sampler.evaluate(loss))
        point.append(np.stack(est))
        boots.append(np.stack(samples, 1))
        coverage.append(cover)
    v = np.concatenate(point, axis=-1)
    return v, np.concatenate(boots, axis=-1), np.concatenate(coverage, axis=-1)


def grid(device):
    pts, rep, cov = [], [], []
    t = time.monotonic()
    for yr in YEARS:
        a, b, c = advance(Panel(Case("original", yr)), device)
        pts.append(a)
        rep.append(b)
        cov.append(c)
        print(yr, round(time.monotonic() - t, 1), flush=True)
    points = np.stack(pts)
    cv = np.stack(cov).sum(0)
    draws = year_samples(points, np.stack(rep), seed=SEED + 90)["combined"]
    avg = points.mean(0)
    assert avg.shape == (len(MODELS), len(STARTS))
    # Check all overlapping named estimands against the original summary.
    listed = pd.read_csv(TABLES / "windows_summary.csv").query("region=='original'")
    for i, k in enumerate(MODELS):
        for r in listed[listed.model == k].itertuples():
            s, t = BANDS[r.endpoint]
            if t - s + 1 in LENGTHS:
                j = STARTS.index((t - s + 1, s))
                np.testing.assert_allclose(avg[i, j], r.rmse, rtol=0.0, atol=6.0e-9)
    result = []
    for j in (2, 3):
        delta = avg[:2] - avg[j]
        z = draws[:, :2] - draws[:, j, None]
        y = points[:, :2] - points[:, j, None]
        (lo, hi), crit = simultaneous(delta, z)
        a, b = np.quantile(z, [0.025, 0.975], axis=0)
        for i in (0, 1):
            for c, (n, start) in enumerate(STARTS):
                result.append(
                    dict(
                        region="original",
                        model=MODELS[j],
                        baseline=MODELS[i],
                        length=n,
                        start=start,
                        stop=start + n - 1,
                        site_years=cv[0, c],
                        records=cv[1, c],
                        rmse=avg[j, c],
                        base=avg[i, c],
                        gain=delta[i, c],
                        lo=a[i, c],
                        hi=b[i, c],
                        simultaneous_low=lo[i, c],
                        simultaneous_high=hi[i, c],
                        critical=crit,
                        positive=int((y[:, i, c] > 0).sum()),
                        **dict(zip([f"y{yr}" for yr in YEARS], y[:, i, c])),
                    )
                )
    df = pd.DataFrame(result)
    save_table(df, "lead_by_duration", HERE)
    rows = []
    for (model, length), g in df.groupby(["model", "length"]):
        passing = (g.simultaneous_low > 0) & (g.positive >= 3)
        combined = passing.groupby(g.start).all()
        limit = int(combined.cumprod().sum())
        later = list(combined[combined & (combined.index > limit)].index)
        rows.append(
            dict(
                model=model,
                length=length,
                last_start=limit,
                later_positive=" ".join(map(str, later)),
                contrasts=2 * len(STARTS),
            )
        )
    save_table(pd.DataFrame(rows), "advance", HERE)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["identity", "grid"])
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    identity() if args.task == "identity" else grid(args.device)
