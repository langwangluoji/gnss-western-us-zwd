"""Matched differences of effects, resampling whole geometries and both seeds."""

import numpy as np
import pandas as pd


def compare(unit):
    series = []
    for backbone in ("attention", "111"):
        df = unit[unit.backbone == backbone]
        for law in ("M", "G"):
            z = df[df.fit == law].pivot(
                index="template", columns=["arm", "seed"], values="excess"
            )
            assert list(z["signed"].columns) == list(z["unsigned"].columns) == [17, 42]
            d = z["signed"].to_numpy() - z["unsigned"].to_numpy()
            assert d.shape == (24, 2)
            series.append((backbone, law, d))
        series.append((backbone, "M-G", series[-2][2] - series[-1][2]))
    delta = np.stack([d.mean(1) for _, _, d in series], 1)
    estimate = delta.mean(0)
    rng = np.random.default_rng(931722)
    draws = delta[rng.integers(0, 24, (4096, 24))].mean(1)
    se = draws.std(0, ddof=1)
    active = se > 1e-12
    cv = np.quantile(
        np.max(abs((draws - estimate)[:, active] / se[active]), axis=1), 0.95
    )
    rows = []
    for j, (b, law, d) in enumerate(series):
        lo, hi = estimate[j] + np.array([-1, 1]) * cv * se[j]
        seeds = d.mean(0)
        rows.append(
            dict(
                backbone=b,
                law=law,
                delta17=seeds[0],
                delta42=seeds[1],
                effect=estimate[j],
                se=se[j],
                critical=cv,
                lo=lo,
                hi=hi,
                supported=active[j] and hi < 0 and seeds.max() < 0,
            )
        )
    return pd.DataFrame(rows)


def summarize(df, dest, base):
    assert len(df) == 2 * 2 * 2 * 4 * 2 * 2 * 2 * 192
    assert np.isfinite(df.select_dtypes("number")).all().all()
    df.to_csv(base / "per_layout.csv", index=False, float_format="%.15g")
    cols = ["excess", "departure", "twice_alignment", "available", "actual", "oracle"]
    dims = ["fit", "test", "backbone", "arm", "seed", "output", "h"]
    df.groupby(dims)[cols].mean().to_csv(dest / "means.csv", float_format="%.12g")
    df.query("h==0 and output=='point'").groupby(dims[:4] + ["layout"])[
        cols
    ].mean().to_csv(dest / "by_layout.csv", float_format="%.12g")
    primary = df[
        (df.h == 0)
        & (df.output == "point")
        & (df.fit == df.test)
        & df.arm.isin(["signed", "unsigned"])
    ]
    units = primary.groupby(
        ["template", "fit", "backbone", "seed", "arm"], as_index=False
    )[cols[:3]].mean()
    units.to_csv(dest / "units.csv", index=False, float_format="%.17g")
    results = compare(units)
    results.to_csv(dest / "primary.csv", index=False, float_format="%.14g")
    print(results.to_string(index=False))
