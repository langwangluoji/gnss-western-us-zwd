"""Compact summaries of fitted model sensitivity without any verification data."""

import numpy as np
import pandas as pd

from domain import HERE, STORE, inputs, read, digest, table
from geostatistics import FILE
from catalog import SEEDS
from strata import terrain, dynamic, band

SPACE_BANDS = (
    "0_25",
    "25_50",
    "50_100",
    "100_150",
    "150_300",
    "300_600",
    "600_1000",
    "1000_5000",
)
HEIGHT_BANDS = ("0_100", "100_250", "250_500", "500_1000", "1000_5000")


def groups(shape, variables):
    yield "all", "all", np.ones(shape, bool)
    for key, (codes, labels) in variables.items():
        code = np.broadcast_to(codes, shape)
        for j, label in enumerate(labels):
            take = code == j
            if take.any():
                yield key, label, take


def compact(values, labels, mask, **meta):
    assert values.shape[:-1] == mask.shape and values.shape[-1] == len(labels)
    a = values[mask].astype(float)
    assert np.isfinite(a).all()
    if not len(a):
        return []
    avg = a.mean(0)
    root = np.sqrt((a * a).mean(0))
    lo, med, hi = np.quantile(a, [0.1, 0.5, 0.9], axis=0)
    return [
        dict(
            **meta,
            measure=key,
            n=len(a),
            mean=avg[i],
            rms=root[i],
            p10=lo[i],
            p50=med[i],
            p90=hi[i],
        )
        for i, key in enumerate(labels)
    ]


def summaries():
    record = read(HERE / "probe_audit.json")
    sample = inputs()
    with np.load(FILE) as f:
        geometry = dynamic(sample, f)
    rows = []
    for seed in SEEDS:
        path = STORE / f"probes/diagnostic_{seed}.npz"
        assert digest(path) == record["results"][str(seed)]["data"]
        with np.load(path) as f:
            ix = f["ix"]
            pick = f["chosen"]
            readout, ref = f["readout"], f["refs"]
            summary = np.concatenate((f["summary"], f["space"], f["height"]), axis=2)
        n, m = readout.shape[:2]
        x = sample["q"].astype(float)
        y = sample["g"].astype(float)
        base = terrain(x)
        source = terrain(y)
        ref_labels = record["reference_variables"]
        labels = (
            record["sensitivity_variables"]
            + [f"km_{k}" for k in SPACE_BANDS]
            + [f"dz_{k}" for k in HEIGHT_BANDS]
        )
        active = ref[:, :, 4:8].sum(2) > 0.5
        present = ref[:, :, 1] > 0.5
        source["availability"] = (
            band(ref[:, :, 2], [0.5, 0.9, 0.99]),
            ["<50%", "50-90%", "90-99%", ">=99%"],
        )
        source["measured"] = (present.astype(int), ["absent", "present"])
        for k in ("count", "season", "variation_6h"):
            keys, names = geometry[k]
            source[k] = keys[ix], names
        for key, label, mask in groups(active.shape, source):
            rows.extend(
                compact(
                    ref,
                    ref_labels,
                    mask & active,
                    seed=seed,
                    type="reference",
                    lead=-1,
                    group=key,
                    level=label,
                )
            )
        for key in (
            "nearest_km",
            "height_gap_m",
            "observed_100km",
            "count",
            "position",
            "closest_scheduled",
            "variation_6h",
            "season",
        ):
            cat, levels = geometry[key]
            base[key] = (cat[ix], levels)
        for key, label, mask in groups((n, m), base):
            subsample = np.take_along_axis(mask, pick, 1).ravel()
            for k, lead in enumerate((0, 6)):
                meta = dict(seed=seed, lead=lead, group=key, level=label)
                rows.extend(
                    compact(
                        readout[:, :, lead, :],
                        record["query_variables"],
                        mask,
                        type="read",
                        **meta,
                    )
                )
                rows.extend(
                    compact(
                        summary[:, k, :], labels, subsample, type="derivative", **meta
                    )
                )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    frame = summaries()
    # Avoid calling a quantile of a mixture the mixture of quantiles.
    compact = frame.groupby(
        ["type", "group", "level", "lead", "measure"], as_index=False
    ).agg(
        n_per_fit=("n", "mean"),
        mean=("mean", "mean"),
        rms_mean=("rms", "mean"),
        avg_p10=("p10", "mean"),
        avg_median=("p50", "mean"),
        avg_p90=("p90", "mean"),
    )
    table(HERE / "mechanism_averages.csv", compact)
    table(HERE / "mechanism_seeds.csv", frame[frame.group == "all"])
    print(
        compact[compact.group == "all"]
        .pivot(index=["type", "measure"], columns="lead", values="mean")
        .round(4)
        .to_string()
    )
