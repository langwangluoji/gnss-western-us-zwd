"""Frozen response compared with the exact prediction update due to unique reports."""

import numpy as np
import pandas as pd
from predict_motion import stored, members, PRED
from panel_motion import CACHE
from world import HERE, OUT, sha, write_json

DEST = HERE / "innovation"
KEYS = ["backbone", "arm", "output", "h"]
COLS = [
    "information",
    "response",
    "alignment",
    "missed",
    "common",
    "useful",
    "excess",
    "one_draw",
]


def components(f, twin, post, rep, base):
    """Use paired loss moments. No conditioning on the realized target or direction."""

    def avg(z):
        return z.mean(axis=(-2, -1))

    df = f - twin
    dm = post - rep
    information = avg(dm**2) / 2
    response = avg(df**2) / 2
    alignment = avg(df * dm) / 2
    missed = avg((df - dm) ** 2) / 2
    common = avg((f - post) * (twin - rep))
    excess = avg(((f - post) ** 2 + (twin - rep) ** 2) / 2)
    useful = 2 * alignment - response
    np.testing.assert_allclose(excess, common + missed, atol=1.0e-10)
    np.testing.assert_allclose(information - useful, missed, atol=1.0e-10)
    return dict(
        information=information,
        response=response,
        alignment=alignment,
        missed=missed,
        common=common,
        useful=useful,
        excess=excess,
        one_draw=avg(((post - base) ** 2 + (rep - base) ** 2) / 2),
    )


def summarize(units):
    rng = np.random.default_rng(811091)
    indices = rng.integers(0, 24, size=(4096, 24))
    rows = []
    for key, x in units.groupby(KEYS):
        measures = {}
        for k in ("block", "spread"):
            w = x[x["mask"] == k].groupby("template")[COLS].mean()
            assert list(w.index) == list(range(200, 224))
            v = w.to_numpy()
            stats = pd.DataFrame(
                np.vstack([v.mean(0), v[indices].mean(1)]), columns=COLS
            )
            assert (stats.information > 0).all()
            stats["fraction"] = stats.useful / stats.information
            measures[k] = stats
        measures["block_minus_spread"] = measures["block"] - measures["spread"]
        for k, q in measures.items():
            for metric in q:
                lo, hi = np.quantile(q[metric].values[1:], [0.025, 0.975])
                rows.append(
                    dict(zip(KEYS, key))
                    | dict(
                        mask=k, metric=metric, estimate=q[metric].iloc[0], lo=lo, hi=hi
                    )
                )
    return pd.DataFrame(rows)


def score(keys, original, repeat):
    tags = pd.DataFrame([k[1:] for k in keys], columns=["template", "layout", "mask"])
    rows = []
    archives = {}
    for b, a, s in members():
        first, second = [
            stored(case, b, a, s)["pred"].astype(float)
            for case in ("main", "innovation")
        ]
        name = f"{b}_{a}_{s}"
        archives[name] = sha(PRED / "innovation" / (name + ".json"))
        z = [first, second, original["post"], repeat["post"], repeat["anchor"]]
        for output in ("point", "pair"):
            values = (
                z if output == "point" else [v[:, :, ::2] - v[:, :, 1::2] for v in z]
            )
            for h in (0, 6):
                stats = components(*(v[..., h] for v in values))
                rows.append(
                    tags.assign(backbone=b, arm=a, seed=s, output=output, h=h, **stats)
                )
    frame = pd.concat(rows, ignore_index=True)
    assert len(frame) == 9216
    units = frame.groupby(KEYS + ["seed", "template", "mask"], as_index=False)[
        COLS
    ].mean()
    summary = summarize(units)
    assert len(units) == 2304 and len(summary) == 648
    audit = summary.query("mask=='block_minus_spread' and metric=='information'").merge(
        pd.read_csv(HERE / "sampling/risk.csv").query(
            "contrast=='mask' and metric=='posterior'"
        )[KEYS + ["effect"]],
        on=KEYS,
    )
    audit["residual"] = audit["estimate"] + audit["effect"]
    main = summary.query("output=='point' and h==0 and arm=='signed'")
    print(
        main.pivot(index=["backbone", "mask"], columns="metric", values="estimate")
        .round(4)
        .to_string()
    )
    print(
        audit.groupby(["output", "h"])[["estimate", "effect", "residual"]]
        .mean()
        .round(4)
    )
    DEST.mkdir(exist_ok=True)
    frame.to_csv(OUT / "innovation_cases.csv", index=False, float_format="%.14g")
    tables = {
        "units.csv": units,
        "summary.csv": summary,
        "identity.csv": audit[KEYS + ["estimate", "effect", "residual"]],
    }
    for name, v in tables.items():
        v.to_csv(DEST / name, index=False, float_format="%.15g")
    write_json(
        DEST / "manifest.json",
        dict(
            sources={
                k: sha(HERE / k)
                for k in (
                    "innovation_design.json",
                    "innovation_score.py",
                    "conditional_replay.py",
                    "world.py",
                    "predict_motion.py",
                    "synthetic/manifest.json",
                    "sampling/risk.csv",
                )
            },
            tables={k: sha(DEST / k) for k in tables},
            metadata=archives,
            replicate=sha(CACHE / "innovation.json"),
            scope="Synthetic conditional resampling. In each mask 100 shared and 32 unique reports. Fixed neural fits. Pointwise intervals over 24 templates. Fractions use ratios of means.",
        ),
    )
