"""Fixed, interpretable terrain and observation groups. All distances are projected."""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from catalog import means
from domain import table
from geostatistics import FILE
from resampling import ratio, endpoints, ENDPOINTS

MODELS = (
    "111",
    "110",
    "101",
    "011",
    "000",
    "still",
    "short",
    "terrain",
    "full_raw",
    "full_relative",
    "column_adaptive",
    "column_fixed",
    "continued",
    "kriging",
    "idw",
    "attention",
    "trees",
    "wave",
    "same_absolute",
    "opposite_absolute",
    "opposite_relative",
    "shared_gate",
    "cap336",
)


def band(x, cuts):
    v = np.asarray(x)
    assert v.size > 0 and np.isfinite(v).all()
    return np.searchsorted(cuts, v, side="right")


def terrain(q):
    return dict(
        altitude_m=(band(3000 * q[:, 2], [500, 1500]), ["<500", "500-1500", ">=1500"]),
        slope_pct=(
            band(10 * np.linalg.norm(q[:, 3:5], axis=1), [0.5, 1.5]),
            ["<0.5", "0.5-1.5", ">=1.5"],
        ),
        relief_m=(band(500 * q[:, 5], [250, 400]), ["<250", "250-400", ">=400"]),
        terrain_offset_m=(
            band(1000 * q[:, 6], [-150, 150]),
            ["<-150", "-150 to 150", ">=150"],
        ),
        coast_km=(
            band(500 * q[:, 7], [50, 200, 500]),
            ["<50", "50-200", "200-500", ">=500"],
        ),
    )


def dynamic(sample, reference):
    ts = sample["ts"]
    monthly = pd.DatetimeIndex(ts.astype("datetime64[h]")).month.values
    date = pd.DatetimeIndex(ts.astype("datetime64[h]")).year.values
    q50, q90 = np.quantile(reference["variation"], [0.5, 0.9])
    return dict(
        nearest_km=(
            band(reference["km"], [25, 50, 100, 150, 250]),
            ["<25", "25-50", "50-100", "100-150", "150-250", ">=250"],
        ),
        height_gap_m=(
            band(abs(reference["dh"]), [100, 300, 600, 1000]),
            ["<100", "100-300", "300-600", "600-1000", ">=1000"],
        ),
        source_minus_query_m=(
            band(reference["dh"], [-500, -100, 100, 500]),
            ["<-500", "-500 to -100", "-100 to 100", "100-500", ">=500"],
        ),
        observed_100km=(
            band(reference["within100"], [1, 3, 6]),
            ["0", "1-2", "3-5", ">=6"],
        ),
        count=(
            band(reference["count"][:, None], [140, 144]),
            ["<140", "140-143", ">=144"],
        ),
        position=(reference["interior"].astype(int), ["exterior", "interior"]),
        closest_scheduled=(
            reference["scheduled_nearest_observed"].astype(int),
            ["absent", "present"],
        ),
        variation_6h=(
            band(reference["variation"][:, None], [q50, q90]),
            ["below median", "median to P90", "upper decile"],
        ),
        season=((monthly[:, None] % 12) // 3, ["DJF", "MAM", "JJA", "SON"]),
        month=(monthly[:, None] - 1, [str(k) for k in range(1, 13)]),
        year=(date[:, None] - 2025, ["2025", "2026"]),
    )


def grouping(sample, reference):
    shape = len(sample["ts"]), len(sample["q"])
    data = {**terrain(sample["q"].astype(float)), **dynamic(sample, reference)}
    rows = []
    masks = []
    for key, (values, labels) in data.items():
        codes = np.broadcast_to(values, shape)
        assert codes.min() >= 0 and codes.max() < len(labels)
        for i, label in enumerate(labels):
            select = codes == i
            if select.any():
                rows.append(
                    dict(
                        group=key,
                        level=label,
                        order=i,
                        proposed=int(select.sum()),
                        proposed_sites=int(select.any(0).sum()),
                    )
                )
                masks.append(select)
    return rows, masks


def design(masks):
    nt, n = masks[0].shape
    # Every row computes a within-station sum for a single stratum.
    col = []
    row = []
    for k, take in enumerate(masks):
        i = np.flatnonzero(take).astype("i4")
        col.append(i)
        row.append((n * k + i % n).astype("i4"))
    index = np.concatenate(col)
    return csr_matrix(
        (np.ones(len(index), dtype=np.float64), (np.concatenate(row), index)),
        shape=(len(masks) * n, nt * n),
    )


def summarize(sample, y, lat, names=MODELS, reader=means, minimum=10):
    with np.load(FILE) as f:
        reference = dict(f)
    groups, masks = grouping(sample, reference)
    matrix = design(masks)
    del masks
    t, n, h = y.shape

    def aggregate(x):
        return np.asarray(matrix @ x.reshape(t * n, h)).reshape(len(groups), n, h)

    obs = np.isfinite(y)
    eligible = obs.sum(0) >= 120
    active = obs & eligible[None]
    counts = aggregate(active.astype(float))
    keep = counts >= minimum
    total = (counts * keep).sum(1)
    nsites = keep.sum(1)
    desc = []
    for name in names:
        values = []
        for seed, p in reader(name, lat):
            e = np.where(active, p.astype(float) - y, 0.0)
            se = aggregate(e**2)
            station = np.sqrt(ratio(se, counts))
            macro = ratio(np.where(keep, station, 0).sum(1), nsites)
            pooled = np.sqrt(ratio((se * keep).sum(1), total))
            bias = ratio((aggregate(e) * keep).sum(1), total)
            values.append(
                np.column_stack([endpoints(macro), pooled[:, [0, 6]], bias[:, [0, 6]]])
            )
        summary = np.mean(values, axis=0)
        for i, key in enumerate(groups):
            row = dict(
                model=name,
                **key,
                valid_records=int(counts[i, :, 0].sum()),
                records0=int(total[i, 0]),
                sites0=int(nsites[i, 0]),
                sites6=int(nsites[i, 6]),
                min_records=minimum,
                **dict(
                    zip(
                        ENDPOINTS + ["pooled0", "pooled6", "bias0", "bias6"], summary[i]
                    )
                ),
            )
            desc.append(row)
    return pd.DataFrame(desc)


def run(sample, y, lat, folder):
    summary = summarize(sample, y, lat)
    table(folder / "subgroups.csv", summary)
    return summary
