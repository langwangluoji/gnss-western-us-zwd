"""Separate matched mask geometry, Bayes risk and neural excess on the saved panels."""

import json
import numpy as np
import pandas as pd

from panel_motion import retrieve
from predict_motion import members, stored
from world import HERE, OUT, sha, write_json

DEST = HERE / "sampling"
INDEX = ["template", "layout", "mask"]
AGG = ["backbone", "arm", "output", "h"]
METRICS = ["known", "ambiguity", "posterior", "excess", "risk", "realized"]
rng = np.random.default_rng(831094)
WEIGHTS = (
    np.array([np.bincount(v, minlength=24) for v in rng.integers(24, size=(4096, 24))])
    / 24
)


def choose_two(x):
    return x * (x - 1) // 2


def counts(mask):
    n = mask.sum()
    across = (
        choose_two(n) - choose_two(mask.sum(1)).sum() - choose_two(mask.sum(0)).sum()
    )
    return dict(
        total=n,
        across=across,
        **{
            f"d{h}": choose_two((mask[:, h:] & mask[:, :-h]).sum(0)).sum()
            for h in (1, 3, 6)
        },
    )


def validate(keys, x):
    labels = pd.DataFrame([row[1:] for row in keys], columns=INDEX)
    assert len(labels) == 192
    masks = np.isfinite(x["obs"][:, 0])
    rows = []
    for (template, geo), frame in labels.groupby(INDEX[:2]):
        i, j = frame.index
        assert list(frame["mask"]) == ["block", "spread"]
        for k in ("sign", "issue", "query", "truth", "xy"):
            np.testing.assert_array_equal(x[k][i], x[k][j])
        seen = masks[i] & masks[j]
        np.testing.assert_array_equal(x["obs"][i][:, seen], x["obs"][j][:, seen])
        a, b = masks[[i, j]]
        assert not (a == b).all()
        for axis in (0, 1):
            np.testing.assert_array_equal(a.sum(axis), b.sum(axis))
        np.testing.assert_array_equal(a[:, ::-1].argmax(1), b[:, ::-1].argmax(1))
        for idx in (i, j):
            rows.append(
                dict(
                    template=template,
                    layout=geo,
                    mask=labels.loc[idx, "mask"],
                    **counts(masks[idx]),
                )
            )
    v = pd.DataFrame(rows)
    assert v.total.nunique() == v.across.nunique() == 1
    return labels, v


def paired(table, cols):
    data = table.set_index(INDEX)[cols]
    b, s = (data.xs(k, level="mask") for k in ("block", "spread"))
    diff = b - s

    def gm(x):
        return x.groupby("template").mean()

    entries = {
        "mask": gm(diff),
        "cluster": gm(
            data.xs("cluster", level="layout") - data.xs("open", level="layout")
        ),
    }
    entries.update(
        {
            f"mask_{k}": diff.xs(k, level="layout")
            for k in ("open", "cluster", "line", "narrow")
        }
    )
    entries["interaction"] = entries["mask_cluster"] - entries["mask_open"]
    for tag, val in entries.items():
        assert list(val.index) == list(range(200, 224))
        yield tag, val


def reduce_pairs(table, cols):
    for tag, val in paired(table, cols):
        raw = val.to_numpy()
        bounds = np.quantile(WEIGHTS @ raw, [0.025, 0.975], axis=0)
        for key, mean, (lo, hi) in zip(cols, raw.mean(0), bounds.T, strict=True):
            yield dict(contrast=tag, metric=key, effect=mean, lo=lo, hi=hi)


def source():
    cfg = json.loads((HERE / "mechanism/manifest.json").read_bytes())
    records = {}
    for k in ("templates", "evidence"):
        src = OUT / "mechanism" / (k + ".csv")
        assert sha(src) == cfg["raw"][k]
        records[k] = pd.read_csv(src, float_precision="round_trip")
    return records


def evaluate(labels, obs, table):
    ref = table.query("output in ['point','pair']").copy()
    ref["known"] = ref.known_var
    ref["ambiguity"] = np.where(ref.layout == "line", ref.total, ref.ambiguous)
    ref["posterior"] = ref.known + ref.ambiguity
    empirical = []
    for b, arm, seed in members():
        y = stored("main", b, arm, seed)["pred"].astype(float)
        for output in ("point", "pair"):

            def loss(target):
                z = y - obs[target]
                if output == "pair":
                    z = z[:, :, ::2] - z[:, :, 1::2]
                return (z * z).mean((1, 2))

            e, r = loss("post"), loss("truth")
            for h in (0, 6):
                empirical.append(
                    labels.assign(
                        backbone=b,
                        arm=arm,
                        seed=seed,
                        output=output,
                        h=h,
                        excess=e[:, h],
                        realized=r[:, h],
                    )
                )
    frame = pd.concat(empirical, ignore_index=True)
    assert len(frame) == 9216
    check = pd.read_csv(HERE / "synthetic/units.csv")
    gp = ["template", "backbone", "arm", "seed"]
    v = frame[frame.h == 0].groupby(gp + ["output"]).excess.mean().unstack()
    np.testing.assert_allclose(
        v, check.set_index(gp).loc[v.index, v.columns], atol=2e-9, rtol=0
    )
    units = frame.groupby(INDEX + AGG, as_index=False)[["excess", "realized"]].mean()
    by = INDEX + ["h", "output"]
    df = units.merge(ref[by + METRICS[:3]], on=by, validate="many_to_one")
    df["risk"] = df.posterior + df.excess
    assert len(df) == 4608 and np.isfinite(df[METRICS]).all().all()
    records = []
    for values, g in df.groupby(AGG):
        for row in reduce_pairs(g, METRICS):
            records.append(dict(zip(AGG, values)) | row)
    return df, pd.DataFrame(records)


def main():
    keys, obs = retrieve("main")
    labels, v = validate(keys, obs)
    original = source()
    support = v.merge(
        original["evidence"][INDEX + ["kl", "bayes_accuracy"]],
        on=INDEX,
        validate="one_to_one",
    )
    data, results = evaluate(labels, obs, original["templates"])
    margins = pd.DataFrame(
        reduce_pairs(support, ["d1", "d3", "d6", "kl", "bayes_accuracy"])
    )
    DEST.mkdir(exist_ok=True)
    tables = {
        "support": support,
        "evidence": margins,
        "risk": results,
        "means": data.groupby(AGG + INDEX[1:])[METRICS].mean().reset_index(),
    }
    private = OUT / "sampling_units.csv"
    data.to_csv(private, index=False, float_format="%.16g")
    # Store paired template shifts for the primary mask and clustering checks, not predictions.
    rows = []
    for key, g in data[(data.h == 0) & (data.output == "point")].groupby(
        ["backbone", "arm"]
    ):
        for tag, w in paired(g, METRICS):
            if tag in ("mask", "cluster"):
                rows.append(
                    w.reset_index().assign(backbone=key[0], arm=key[1], contrast=tag)
                )
    tables["units"] = pd.concat(rows)
    for k, z in tables.items():
        z.to_csv(DEST / (k + ".csv"), index=False, float_format="%.15g")
    write_json(
        DEST / "manifest.json",
        dict(
            sources={
                p: sha(HERE / p)
                for p in (
                    "sampling_audit.json",
                    "sampling_audit.py",
                    "synthetic/manifest.json",
                    "mechanism/manifest.json",
                    "synthetic/units.csv",
                    "panel_motion.py",
                    "predict_motion.py",
                )
            },
            tables={p + ".csv": sha(DEST / (p + ".csv")) for p in tables},
            private=sha(private),
            scope="Post hoc paired decomposition. Mask denotes block minus spread across all four layouts. Cluster denotes cluster minus open. Risk is known variance + ambiguity + neural excess. Realized uses the sampled target. MSE in simulated mm². Pointwise percentile intervals.",
        ),
    )
    print(support.groupby("mask")[["total", "across", "d1", "d3", "d6"]].mean())
    print(
        margins.query(
            "contrast in ['mask','cluster'] and metric in ['kl','bayes_accuracy']"
        )
    )
    print(
        results.query("output=='point' and h==0 and contrast in ['mask','cluster']")
        .pivot(index=["contrast", "backbone", "arm"], columns="metric", values="effect")
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    main()
