"""Evaluate asynchronous reads on a fixed template, then compare paired estimates."""

import numpy as np
import pandas as pd
from pair_read import DEST, WORK, ARMS


def metrics(table, arrays, pred, odd, gate):
    def square(a):
        return (a * a).mean((1, 2))

    data = []
    for h in (0, 6):
        for output in ("point", "pair"):
            p, m, x, z = [
                b[..., h].astype(float)
                for b in (pred, arrays["post"], arrays["target"], odd)
            ]
            if output == "pair":
                p, m, x, z = [a[:, :, ::2] - a[:, :, 1::2] for a in (p, m, x, z)]
            err = p - m
            gain = square(err)
            d = {
                "excess": gain,
                "actual": square(p - x),
                "oracle": square(m - x),
                "gate_zero": square(err - z) - gain,
                "gate_reverse": square(err - 2 * z) - gain,
                "energy": square(z),
                "brier": ((gate - arrays["direction"][..., None]) ** 2).mean((1, 2))
                / 4,
            }
            np.testing.assert_allclose(
                d["gate_reverse"], 2 * (d["gate_zero"] + d["energy"]), atol=1e-9
            )
            data.append(table.assign(output=output, h=h, **d))
    return pd.concat(data, ignore_index=True)


def comparisons(unit):
    effects = []
    for b in ("attention", "111"):
        x = unit[unit.backbone == b].pivot(
            index="template", columns=["arm", "seed"], values="excess"
        )
        assert len(x) == 24 and set(x.columns.get_level_values(0)) == set(ARMS)
        for comp in ("rectangle", "pair_U", "native"):
            difference = x["pair_S"] - x[comp]
            assert list(difference.columns) == [17, 42]
            effects.append((b, comp, difference.to_numpy(), x[comp].to_numpy().mean()))
    delta = np.stack([v.mean(1) for b, c, v, base in effects], axis=1)
    resampled = delta[np.random.default_rng(117314).integers(24, size=(4096, 24))].mean(
        1
    )
    sd = resampled.std(0, ddof=1)
    assert (sd > 1e-10).all()
    coef = np.quantile((abs(resampled - delta.mean(0)) / sd).max(1), 0.95)
    out = []
    for sig, (b, comp, d, base) in zip(sd, effects, strict=True):
        lo, hi = d.mean() + np.array([-1.0, 1.0]) * sig * coef
        relative = -100 * d.mean() / base
        out.append(
            dict(
                backbone=b,
                control=comp,
                control_mse=base,
                pair_S_mse=base + d.mean(),
                delta17=d[:, 0].mean(),
                delta42=d[:, 1].mean(),
                effect=d.mean(),
                lo=lo,
                hi=hi,
                percent=relative,
                critical=coef,
                passes=hi < 0
                and d.mean(0).max() < 0
                and (comp == "native" or relative >= 1.0),
            )
        )
    return pd.DataFrame(out)


def summarize(scores):
    df = pd.concat(scores, ignore_index=True)
    assert (
        len(df) == 16 * 384 * 4 and np.isfinite(df.select_dtypes("number")).all().all()
    )
    # No estimated gate on the native path and no direction label at zero speed.
    df.loc[(df.arm == "native") | (df.law == "still"), "brier"] = np.nan
    blind = df.query(
        "arm=='rectangle' and mask in ['grouped2','staggered2','staggered3']"
    )
    assert blind.energy.max() < 1.0e-8
    assert df.query("arm=='native'").energy.max() == 0
    df.to_csv(WORK / "scores.csv", index=False, float_format="%.15g")
    cols = [
        "excess",
        "actual",
        "oracle",
        "gate_zero",
        "gate_reverse",
        "energy",
        "brier",
    ]
    keys = ["law", "backbone", "arm", "seed", "mask", "output", "h"]
    means = df.groupby(keys)[cols].mean().reset_index()
    group = (
        df.groupby(["layout"] + [k for k in keys if k != "seed"])[cols]
        .mean()
        .reset_index()
    )
    primary = df.query("law=='M' and mask=='staggered3' and output=='point' and h==0")
    units = (
        primary.groupby(["template", "backbone", "arm", "seed"])[cols]
        .mean()
        .reset_index()
    )
    assert len(units) == 384
    effect = comparisons(units)
    DEST.mkdir(exist_ok=True, parents=True)
    for stem, table in [
        ("means", means),
        ("layouts", group),
        ("units", units),
        ("primary", effect),
    ]:
        table.to_csv(
            DEST / (stem + ".csv"),
            index=False,
            float_format="%.16g",
            lineterminator="\n",
        )
    print(effect.round(5).to_string(index=False))
    return bool(effect[effect.control != "native"].passes.all()), bool(
        effect[effect.control == "native"].passes.all()
    )
