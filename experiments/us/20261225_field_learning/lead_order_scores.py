"""Do the GNSS changes tend to follow the direction inferred at issue time?"""

import numpy as np
import pandas as pd

from catalog import SEEDS, PRED
from point_analysis import eligible_mask
from resampling import Blocks, DRAWS, ratio, stats
from law_intervals import pooled
from orientation import pairs
from domain import table
from lead_order_issue import evidence
import lead_order as lead


BANDS = ((0, 150), (0, 50), (50, 100), (100, 150))
PREFIXES = ("forecast", "projected", "loss")
METRICS = (
    "n",
    "energy",
    "observed",
    "loss_zero",
    *lead.AXES,
    "residual",
    "mixed",
    "directed",
    *(f"{a}_{b}" for a in PREFIXES for b in lead.PREDICTIONS),
)


def valid(y):
    match = eligible_mask(y).all(-1)[None] & np.isfinite(y).all(-1)
    return match & (match.sum(1) >= 8)[:, None]


def totals(y, good, mu, i, j, axis, pred, blocks):
    """Accumulate [14-day block, pair, window, measure] on common support."""
    expected = len(y), len(i)
    assert axis.shape == (*expected, len(lead.AXES))
    assert pred.shape == (*expected, len(lead.WINDOWS), len(lead.PREDICTIONS))
    assert y.shape == mu.shape == (*good.shape, 7)
    t = np.zeros((len(blocks.time), len(i), 2, len(METRICS)))
    for group in range(len(t)):
        rows = np.flatnonzero(blocks.t == group)
        r = slice(rows[0], rows[-1] + 1)
        assert len(rows) == r.stop - r.start
        ok = good[r][:, i] & good[r][:, j]
        c = axis[r]
        p = pred[r]
        u = np.where(good[r, :, None], y[r], 0.0).astype(float)
        forecast = mu[r].astype(float)
        d, e = lead.determinant(u, i, j)
        assert np.all(abs(d) <= e * (1 + 1.0e-12) + 1.0e-10)
        mean = lead.determinant(forecast, i, j)[0]
        np.testing.assert_allclose(mean, p[..., 0], atol=1.0e-11, rtol=1.0e-13)
        err = u - forecast
        remainder = lead.determinant(err, i, j)[0]
        a, b = lead.increments(forecast)
        f, h = lead.increments(err)
        mix = (
            a[:, i] * h[:, j]
            + f[:, i] * b[:, j]
            - b[:, i] * f[:, j]
            - h[:, i] * a[:, j]
        ) / 2
        np.testing.assert_allclose(
            d, mean + remainder + mix, atol=2.0e-10, rtol=1.0e-11
        )
        signed = c[..., 0, None]
        values = np.concatenate(
            [
                np.stack([np.ones_like(d), e, d, d * d], -1),
                d[..., None] * c[:, :, None, :],
                np.stack([signed * remainder, signed * mix, signed * d], -1),
                p,
                p * signed[..., None],
                (p - d[..., None]) ** 2,
            ],
            axis=-1,
        )
        assert np.isfinite(values).all()
        t[group] = (values * ok[..., None, None]).sum(0)
    return t


def estimates(a):
    den = a[:, 0]
    cols = {key: ratio(a[:, k], den) for k, key in enumerate(METRICS) if k}
    for name in (*lead.AXES, "residual", "mixed"):
        cols[name] = ratio(cols[name], cols["energy"])
    for name in lead.PREDICTIONS:
        num = cols["projected_" + name]
        cols["signal_" + name] = ratio(num, cols["energy"])
        cols["bias_" + name] = cols["signal_" + name] - cols["current"]
    for key in lead.AXES[1:]:
        cols["current-" + key] = cols["current"] - cols[key]
    for key in ("mean", "parent", "state", "neutral", "opposite"):
        cols["loss_local-" + key] = cols["loss_local"] - cols["loss_" + key]
    for key in ("stop", "reverse", "zero"):
        cols["loss_mean-" + key] = cols["loss_mean"] - cols["loss_" + key]
    np.testing.assert_allclose(
        cols["current"],
        cols["signal_mean"] + cols["residual"] + cols["mixed"],
        atol=1.0e-11,
    )
    np.testing.assert_allclose(
        cols["directed"], cols["current"] * cols["energy"], atol=1.0e-11
    )
    return cols


def summary(sample, parts, b):
    i, j, _, r = pairs(sample["q"])
    out, byseed = [], []
    assert len(parts) == 2
    t = (parts[0] + parts[1]) / 2
    np.testing.assert_array_equal(parts[0][..., 0:4], parts[1][..., 0:4])
    # Seed averages commute with this pooling: E and the valid counts are common.
    for method in ("midpoint", "endpoints", "time"):
        if method != "time":
            weights, idx = b.pair_weights(sample["q"], i, j, method)
            M = np.eye(weights.shape[1])[idx]
        else:
            weights = None
            M = np.ones((len(i), 1))
        for low, high in BANDS if method == "midpoint" else BANDS[:1]:
            ok = (r > low) & (r <= high)
            if not ok.any():
                continue
            grid = np.einsum("tpwk,pg->twgk", t[:, ok], M[ok], optimize=True)
            for w, name in enumerate(lead.WINDOWS):
                v = pooled(grid[:, w], b.B, weights)
                if v[0, 0] == 0:
                    continue
                measures = estimates(v)
                family = (
                    lead.FAMILY
                    if (method, low, high, w) == ("midpoint", 0, 150, 0)
                    else None
                )
                tab = stats(measures, simultaneous=family)
                record = dict(
                    window=name,
                    band=high if (low, high) != (0, 150) else "all",
                    method=method,
                    records=int(v[0, 0]),
                    pairs=int((t[:, ok, w, 0].sum(0) > 0).sum()),
                )
                out.append(tab.assign(**record))
                if method == "midpoint":
                    values = []
                    for seed, raw in zip(SEEDS, parts):
                        sums = raw[:, ok, w].sum((0, 1))[None]
                        local = {key: float(x[0]) for key, x in estimates(sums).items()}
                        byseed.append(dict(seed=seed, **record, **local))
                        values.append(list(local.values()))
                    np.testing.assert_allclose(
                        np.mean(values, 0), tab.estimate, rtol=1.0e-9, atol=1.0e-9
                    )
    return pd.concat(out, ignore_index=True), pd.DataFrame(byseed)


def run(sample, y, folder, seal, draws=DRAWS):
    assert seal["fixed"]["lead_order"] == evidence()
    b = Blocks(sample["ts"], sample["q"], draws=draws)
    i, j, _, r = pairs(sample["q"])
    good = valid(y)
    parts = []
    for seed in SEEDS:
        with (
            np.load(lead.path(seed)) as f,
            np.load(PRED / f"continued_{seed}.npz") as p,
        ):
            for key, ref in dict(
                ts=sample["ts"], names=sample["names"], i=i, j=j, distance=r
            ).items():
                np.testing.assert_array_equal(f[key], ref)
            parts.append(totals(y, good, p["p"], i, j, f["axis"], f["pred"], b))
    tab, member = summary(sample, parts, b)
    n = int((good[:, i] & good[:, j]).sum())
    assert (tab.loc[tab.band == "all", "records"] == n).all()
    assert sorted(tab.name[tab.sim_lo.notna()]) == sorted(lead.FAMILY)
    table(folder / "lead_order_scores.csv", tab)
    table(folder / "lead_order_members.csv", member)
