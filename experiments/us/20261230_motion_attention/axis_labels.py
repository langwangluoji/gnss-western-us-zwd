"""Reverse axis labels in a frozen read, preserving the coordinate frame."""

import numpy as np
import pandas as pd
from world import HERE, sha, write_json


def comparison(eu, pu, es, ps):
    """Array inputs are masked equally and have one common target."""
    assert eu.shape == pu.shape == es.shape == ps.shape
    ok = np.isfinite(eu)
    np.testing.assert_array_equal(ok, np.isfinite(es))
    assert ok.any() and np.isfinite(pu).all() and np.isfinite(ps).all()
    u, p, s, q = (v[ok].astype(float) for v in (eu, pu, es, ps))

    def loss(x):
        return np.mean(x * x)

    # S: sign of the evidence and half difference both flip.
    # U: only the half difference flips. Swap all axes together.
    reverse = u - 2 * p
    averaged = (loss(u) + loss(reverse)) / 2
    np.testing.assert_allclose(averaged, loss(u - p) + loss(p), atol=1.0e-10, rtol=0)
    return dict(
        n=len(u),
        signed=loss(s),
        unsigned=loss(u),
        U_swapped=loss(reverse),
        U0=loss(u - p),
        S0=loss(s - q),
        U_term=loss(p),
        S_term=loss(q),
        label_average=averaged,
        delta=loss(s) - loss(u),
        adjusted=loss(s) - loss(u - p),
    )


def run():
    from panel_motion import retrieve
    from predict_motion import stored

    keys, r = retrieve("main")
    templates = np.array([k[1] for k in keys])
    assert len(keys) == 192 and np.array_equal(
        np.unique(templates), np.arange(200, 224)
    )
    post = r["post"][..., 0]
    results = []
    for b in ("attention", "111"):
        for seed in (17, 42):

            def inputs(arm):
                v = stored("main", b, arm, seed)
                p = v["odd"][..., 0].astype(float)
                sign = -1 if arm == "signed" else 1
                other = -v["unit"][..., 0] * (sign * v["gate"])
                np.testing.assert_allclose(other, -sign * p, atol=1.0e-5, rtol=1.0e-5)
                return v["pred"][..., 0].astype(float) - post, p

            x = (*inputs("unsigned"), *inputs("signed"))
            for name, data in (
                ("point", x),
                ("pair", [v[..., ::2] - v[..., 1::2] for v in x]),
            ):
                for k in np.unique(templates):
                    row = comparison(*(v[templates == k] for v in data))
                    results.append(
                        dict(backbone=b, seed=seed, output=name, template=k, **row)
                    )
    table = pd.DataFrame(results)
    assert len(table) == 192
    for key in ("signed", "unsigned"):
        unit = pd.read_csv(HERE / "synthetic/units.csv").query("arm==@key")
        cols = ["backbone", "template", "seed"]
        check = table.pivot(index=cols, columns="output", values=key)
        np.testing.assert_allclose(
            check,
            unit.set_index(cols).loc[check.index, check.columns],
            atol=1e-7,
            rtol=0,
        )
    dest = HERE / "orientation"
    dest.mkdir(exist_ok=True)
    summary = (
        table.groupby(["backbone", "output", "seed"])
        .mean()
        .drop(columns=["template", "n"])
    )
    summary.to_csv(dest / "summary.csv", float_format="%.14g")
    table.to_csv(dest / "units.csv", index=False, float_format="%.14g")
    write_json(
        dest / "manifest.json",
        dict(
            sources={
                k: sha(HERE / k)
                for k in (
                    "attention_capacity_plan.json",
                "axis_labels.py",
                    "synthetic/units.csv",
                    "motion.py",
                    "predict_motion.py",
                    "panel_motion.py",
                )
            },
            tables={k: sha(dest / k) for k in ("summary.csv", "units.csv")},
            units="Synthetic square mm relative to the correct posterior on the original 24 templates. Label_average averages squared losses. U0 averages predictions. S0 zeroes the directional term on the signed fit.",
        ),
    )
    print(summary.groupby(level=[0, 1]).mean().round(5).to_string())


if __name__ == "__main__":
    run()
