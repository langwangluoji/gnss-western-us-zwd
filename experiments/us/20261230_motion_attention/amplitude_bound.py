"""A lower bound on the loss from keeping all relative report weights fixed."""

import argparse

import numpy as np
import pandas as pd

from affine_ceiling import Context, KEYS
from conditional_filter import partition
from training_moments import filters, verify_or_write
from world import HERE, CASES, GAPS, VELOCITY, blocks, layout

FILES = (
    "amplitude_design.json",
    "amplitude_bound.py",
    "affine_ceiling.py",
    "affine/units.csv",
    "affine/manifest.json",
    "filter/units.csv",
    "conditional_filter.py",
    "training_moments.py",
    "world.py",
    "protocol.json",
)


def optimal(model, c):
    """Unrestricted slope, lower metric and loss of w0 + g w1, for each target."""
    g = np.tanh(model.offset + ((c @ model.quadratic) * c).sum(1, keepdims=True))
    x, z = c @ model.dx, c @ model.dz
    d = 1 + g * model.v
    a = 1 - g**2
    zi = z / d
    k = (model.p0 + g[:, :, None] * model.p1) / d[:, None, :]
    scale = a / (1 + a * (z * zi).sum(1, keepdims=True))
    u = scale * (x - np.einsum("btj,bj->bt", k, z))
    k += u[:, :, None] * zi[:, None, :]
    r = k - model.w0 - g[:, :, None] * model.w1
    gap = np.einsum("btj,btj,bj->bt", r, r, d) + a * np.einsum("btj,bj->bt", r, z) ** 2
    return k, d, gap


def lower(k, second, metric):
    """Half the squared smaller singular value in the shared diagonal metric."""
    p = np.einsum("btj,btj,bj->bt", k, k, metric)
    q = np.einsum("btj,btj,bj->bt", second, second, metric)
    r = np.einsum("btj,btj,bj->bt", k, second, metric)
    return (p + q - np.hypot(p - q, 2 * r)) / 4


def integrate(model, y):
    (k, d, a), (second, e, b) = [optimal(model, y @ root.T) for root in model.chol]
    loss = lower(k, second, np.minimum(d, e))
    return np.stack([loss, (a + b) / 2], axis=1)


def design(k, geo, gap):
    grid = layout(k, geo, gap)
    shared = layout(k, geo, GAPS[1 - GAPS.index(gap)]).mask[grid.mask]
    assert shared.sum() == 100 and len(shared) == 132
    cs, bs, ts = zip(*(blocks(grid, s * VELOCITY) for s in (1, -1)), strict=True)
    ops = list(filters())
    t = np.vstack([r[2] for r in ops])
    cond = partition(cs, [t @ b for b in bs], [t @ a @ t.T for a in ts], shared)
    model = Context(*cond, len(t))
    rng = np.random.default_rng([274093, k, CASES.index((geo, gap))])
    count = 128 if geo == "line" else 32768
    values = np.concatenate(
        [
            integrate(model, rng.standard_normal((min(512, count - i), 100)))
            for i in range(0, count, 512)
        ]
    )
    assert np.isfinite(values).all() and values.min() > -1.0e-10
    if geo == "line":
        assert abs(values).max() < 1.0e-10
        values.fill(0)
    rows, j = [], 0
    for h, output, op in ops:
        loss, gap1 = values[:, :, j : j + len(op)].mean(2).T
        j += len(op)
        margin = loss - gap1
        rows.append(
            dict(
                template=k,
                layout=geo,
                mask=gap,
                h=h,
                output=output,
                loss_lower=loss.mean(),
                gate_gap=gap1.mean(),
                margin=margin.mean(),
                se_loss=loss.std(ddof=1) / np.sqrt(count),
                se_gate=gap1.std(ddof=1) / np.sqrt(count),
                se_margin=margin.std(ddof=1) / np.sqrt(count),
            )
        )
    return rows


def summarize(df, layouts=False):
    by = (["layout"] if layouts else []) + ["mask", "h", "output"]
    g = df.groupby(by)
    cols = [
        "information",
        "fixed",
        "scale_upper",
        "gated",
        "affine",
        "loss_lower",
        "margin",
    ]
    s = g[cols].mean()
    for col in ("se_loss", "se_margin"):
        s[col] = np.sqrt(g[col].apply(lambda x: (x * x).sum())) / g.size()
    for col in cols[1:] + ["se_margin"]:
        s[col + "_fraction"] = s[col] / s.information
    s["separated"] = (s.margin > 5 * s.se_margin) & (s.se_margin_fraction < 0.002)
    return s.reset_index()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    rows = []
    for k in range(200, 224):
        for geo, gap in CASES:
            rows.extend(design(k, geo, gap))
        print("Integrated", k, flush=True)
    df = pd.DataFrame(rows)
    for directory, fields in [
        ("affine", ["information", "gated", "affine", "extra_context", "mc_se"]),
        ("filter", ["fixed"]),
    ]:
        base = pd.read_csv(HERE / directory / "units.csv")
        df = df.merge(base[KEYS + fields], on=KEYS, validate="one_to_one")
        assert len(df) == len(base) == 768
    np.testing.assert_allclose(df.gate_gap, df.extra_context, rtol=1e-9, atol=1.0e-10)
    np.testing.assert_allclose(df.se_gate, df.mc_se, rtol=1e-9, atol=1.0e-10)
    df["scale_upper"] = df.affine - df.loss_lower
    np.testing.assert_allclose(df.gated - df.scale_upper, df.margin, atol=1.0e-10)
    assert (df.scale_upper + 6 * df.se_margin + 1.0e-9 >= df.fixed).all()
    means = summarize(df)
    print(means.round(7).to_string(index=False))
    verify_or_write(
        HERE / "amplitude",
        FILES,
        {"means.csv": means, "units.csv": df, "layouts.csv": summarize(df, True)},
        args.verify,
        "Known-law, arbitrary real amplitude on one fixed row per target. A positive margin lower bounds the gain of w0+g w1. No neural fits or real data.",
    )


if __name__ == "__main__":
    main()
