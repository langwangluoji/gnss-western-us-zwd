"""Paired empirical diagnostics for the directions of cross-innovation lag blocks."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from domain import HERE, read, table
from catalog import PRED, SEEDS
from innovations import trajectory
from lag_fit import weights
from spectral import basis, lift, PAIR
from spectral_fit import EXT, evidence
from resampling import Blocks, DRAWS, stats, time_sum, ratio
from law_intervals import pooled
from point_analysis import eligible_mask

BANDS = ((0, 150), (0, 50), (50, 100), (100, 150))
AXES = ("east", "north", "adaptive", "shuffled")
FAMILY = ("east", "north", "adaptive", "adaptive-shuffled")
METRICS = (
    "n",
    "distance",
    "observed_even",
    "observed_odd",
    "fixed_even",
    "fixed_odd",
    "state_even",
    "state_odd",
)
LEADS = ("1", "2", "3", "4", "5", "6", "1to2")


def white(y, base=PRED):
    """Temporal whitening of the two scored members on the same panel."""
    good = np.isfinite(y).all(-1) & eligible_mask(y).all(-1)[None]
    good &= (good.sum(1) >= 8)[:, None]
    cal = np.asarray(read(HERE / "dependence_fit.json")["scale"])
    out = []
    for seed in SEEDS:
        with np.load(base / f"continued_{seed}.npz") as pkt:
            # Only complete vectors are passed to LAPACK.
            F, R = pkt["f"], pkt["r"]
            later = np.linalg.cholesky(
                trajectory(F[good].astype(float), R[good].astype(float))
            )
            err = (y[good].astype(float) - pkt["p"][good]) / (cal * pkt["s"][good])
            z = np.zeros_like(y, dtype=float)
            z[good] = np.linalg.solve(later, err[..., None])[..., 0]
            out.append(z)
            del F, R, later
    return np.stack(out, -1), good


def axes(d, u, shuffle):
    dx, dy = d.T
    current = np.sign(u @ d.T)
    return dict(
        east=np.sign(dx)[None] * (np.abs(dx) >= np.abs(dy)),
        north=np.sign(dy)[None] * (np.abs(dx) < np.abs(dy)),
        adaptive=current,
        shuffled=current[shuffle],
    )


def pairs(q):
    q = np.asarray(q, float)
    x = q[:, :2] * 1000
    r = cdist(x, x)
    i, j = np.where(np.triu((r > 0) & (r <= 150), 1))
    return i, j, x[j] - x[i], r[i, j]


def products(z, i, j, k, later):
    p = (z[:, i, k] * z[:, j, later]).mean(-1)
    m = (z[:, j, k] * z[:, i, later]).mean(-1)
    return 0.5 * (p + m), 0.5 * (p - m)


def local_products(z, good):
    # Site-trajectory identity expects zero for different innovations and
    # one for equal indices. No empirical re-scaling is applied.
    rows = []
    for k, later in [*[(i, i) for i in range(7)], *PAIR]:
        observed = (z[:, :, k, :] * z[:, :, later, :])[good]
        rows.append(
            dict(
                first=k,
                second=later,
                records=len(observed),
                model=float(k == later),
                observed=observed.mean(),
                seed17=observed[:, 0].mean(),
                seed42=observed[:, 1].mean(),
            )
        )
    return pd.DataFrame(rows)


def totals(blocks, q, z, good, u, permutation, fixed, state):
    i, j, d, r = pairs(q)
    pair_ok = good[:, i] & good[:, j]
    A = basis(q, weights())[:, :, i, j]
    axis = axes(d, u, permutation)
    spatial, idx = blocks.pair_weights(q, i, j, "midpoint")
    nt = len(blocks.time)
    ns = spatial.shape[1]
    mapping = {}
    for name in AXES:
        use = (
            abs(axis[name][0]) > 0
            if name in ("east", "north")
            else np.ones(len(i), bool)
        )
        for lo, hi in BANDS:
            ok = use & (r > lo) & (r <= hi)
            if ok.any():
                mapping[name, lo, hi] = np.eye(ns)[idx] * ok[:, None]
    # Aggregate all pairs once per time block. All contrasts retain these
    # time blocks and the same midpoint-square multiplicities.
    raw = {}
    for h, (k, later) in enumerate(PAIR):
        groups = [str(later - k)] + (["1to2"] if (k, later) == (1, 2) else [])
        ev, od = products(z, i, j, k, later)
        etas = fixed[h, 0] * A[h, 0]
        odds = fixed[h, 1:] @ A[h, 1:]
        even = state[h, 0] * A[h, 0]
        odd = state[h, 1] * (u @ A[h, 1:])
        num = time_sum(pair_ok, blocks.t)
        shared = [
            num,
            num * r,
            time_sum(ev * pair_ok, blocks.t),
            None,
            num * etas,
            None,
            num * even,
            None,
        ]
        for name, sign in axis.items():
            data = list(shared)
            data[3] = time_sum((od * sign) * pair_ok, blocks.t)
            data[5] = time_sum((sign * odds) * pair_ok, blocks.t)
            data[7] = time_sum((sign * odd) * pair_ok, blocks.t)
            grid = np.stack(data, -1)
            for (axisname, lo, hi), M in mapping.items():
                if axisname != name:
                    continue
                values = np.einsum("tpk,ps->tsk", grid, M, optimize=True)
                for label in groups:
                    key = label, name, lo, hi
                    if key not in raw:
                        raw[key] = np.zeros((nt, ns, len(METRICS)))
                    raw[key] += values
    return spatial, raw


def summaries(blocks, spatial, raw):
    rows = []
    comparisons = []
    primary = {}
    for (lead, axisname, lo, hi), grid in raw.items():
        a = pooled(grid, blocks.B, spatial)
        if a[0, 0] == 0:
            continue
        v = {key: ratio(a[:, j], a[:, 0]) for j, key in enumerate(METRICS) if j > 0}
        for m in ("observed", "fixed", "state"):
            v[m + "_forward"] = v[m + "_even"] + v[m + "_odd"]
            v[m + "_backward"] = v[m + "_even"] - v[m + "_odd"]
        for part in ("odd", "even"):
            for model in ("fixed", "state"):
                v[model + "_gap_" + part] = (
                    v[model + "_" + part] - v["observed_" + part]
                )
        rows.append(
            dict(
                lag=lead,
                axis=axisname,
                lo=lo,
                hi=hi,
                records=int(a[0, 0]),
                **{k: w[0] for k, w in v.items()},
            )
        )
        if (lo, hi) == (0, 150):
            comparisons.append(
                stats(v).assign(lag=lead, axis=axisname, records=int(a[0, 0]))
            )
            if lead == "1":
                primary[axisname] = v["observed_odd"]
    primary["adaptive-shuffled"] = primary["adaptive"] - primary["shuffled"]
    return (
        pd.DataFrame(rows),
        pd.concat(comparisons, ignore_index=True),
        stats(primary, simultaneous=FAMILY),
    )


def run(sample, y, folder, seal, draws=DRAWS):
    assert seal["fixed"]["spectral"] == evidence()
    z, good = white(y)
    with np.load(EXT) as d:
        np.testing.assert_array_equal(d["ts"], sample["ts"])
        fixed = lift(d["full"], "full")
        state = d["state"]
        u, perm = d["u"], d["shuffle"]
    blocks = Blocks(sample["ts"], sample["q"], draws=draws)
    spatial, raw = totals(blocks, sample["q"], z, good, u, perm, fixed, state)
    df, ci, sim = summaries(blocks, spatial, raw)
    target = (
        pd.read_csv(folder / "field.csv")
        .query("model=='field_ml' and group=='network'")
        .iloc[0]
    )
    assert target.issues_per_fit == good.any(1).sum()
    np.testing.assert_allclose(target.sites, good.sum() / target.issues_per_fit)
    table(folder / "orientation.csv", df)
    table(folder / "orientation_ci.csv", ci)
    table(folder / "orientation_family.csv", sim)
    table(folder / "whitened_local.csv", local_products(z, good))
