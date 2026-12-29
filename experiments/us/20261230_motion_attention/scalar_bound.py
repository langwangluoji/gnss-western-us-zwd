"""Upper bound for slopes using only the posterior sign mean of shared reports."""

import argparse

import numpy as np
import pandas as pd
from scipy.linalg import eigh

from affine_ceiling import Context, KEYS
from conditional_filter import partition
from training_moments import filters, verify_or_write
from world import HERE, CASES, GAPS, VELOCITY, blocks, layout

FILES = (
    "scalar_bound_design.json",
    "scalar_bound.py",
    "affine_ceiling.py",
    "affine/units.csv",
    "affine/manifest.json",
    "conditional_filter.py",
    "training_moments.py",
    "world.py",
    "protocol.json",
)


class Squares:
    """Integrate over every possible set of signs of common-report coordinates."""

    def __init__(self, cs, model):
        self.a, self.basis = eigh(cs[0] - cs[1], (cs[0] + cs[1]) / 2)
        self.a /= 2
        self.model = model
        # The mixed conditional covariance adds a rank-one outer product per
        # history. The off-diagonal powers vanish given the squared modes.
        dx = np.linalg.solve(self.basis, model.dx)
        dz = np.linalg.solve(self.basis, model.dz)
        self.outer = (dz[:, :, None] * np.hstack((dz, dx))[:, None, :]).reshape(
            len(dx), -1
        )

    def moments(self, c):
        q = (c @ self.basis) ** 2
        odds = (q @ (self.a / (1 - self.a**2)) - np.arctanh(self.a).sum()) / 2
        g = np.tanh(odds)
        b = self.model
        j = len(b.v)
        r = ((q * (1 - g * g)[:, None]) @ self.outer).reshape(len(c), j, -1)
        idx = np.arange(j)
        r[:, idx, idx] += 1 + g[:, None] * b.v
        r[:, :, j:] += b.p0.T + g[:, None, None] * b.p1.T
        return g, r[:, :, :j], r[:, :, j:]

    def improvement(self, c):
        """Conditional gain over W0+g W1, per target coordinate."""
        g, v, p = self.moments(c)
        w = self.model.w0.T + g[:, None, None] * self.model.w1.T
        d = p - v @ w
        return (np.linalg.solve(v, d) * d).sum(1)


def design(k, geo, gap):
    grid = layout(k, geo, gap)
    shared = layout(k, geo, GAPS[1 - GAPS.index(gap)]).mask[grid.mask]
    cs, bs, ts = zip(*(blocks(grid, s * VELOCITY) for s in (1, -1)), strict=True)
    ops = list(filters())
    t = np.vstack([r[2] for r in ops])
    cond = partition(cs, [t @ b for b in bs], [t @ a @ t.T for a in ts], shared)
    model = Context(*cond, len(t))
    sq = Squares(cond[0], model)
    spacing = np.diff(sq.a).min()
    rng = np.random.default_rng([274093, k, CASES.index((geo, gap))])
    count = 128 if geo == "line" else 32768
    batches = []
    for start in range(0, count, 512):
        y = rng.standard_normal((min(512, count - start), len(sq.a)))
        gains = []
        for root in model.chol:
            c = y @ root.T
            gains.append(np.stack((sq.improvement(c), model.improvement(c)), axis=1))
        batches.append((gains[0] + gains[1]) / 2)
    gains = np.concatenate(batches)
    assert np.isfinite(gains).all() and gains.min() > -1e-8
    if geo == "line":
        assert np.max(np.abs(gains)) < 1e-10
        gains.fill(0.0)
    rows = []
    start = 0
    for h, out, op in ops:
        g, d = gains[:, :, start : start + len(op)].mean(2).T
        start += len(op)
        rows.append(
            dict(
                template=k,
                layout=geo,
                mask=gap,
                output=out,
                h=h,
                min_spacing=spacing,
                above_gate=g.mean(),
                beyond_squares=(d - g).mean(),
                se_above=g.std(ddof=1) / np.sqrt(count),
                se_beyond=(d - g).std(ddof=1) / np.sqrt(count),
                se_all=d.std(ddof=1) / np.sqrt(count),
            )
        )
    return rows


def summary(units, split=False):
    keys = (["layout"] if split else []) + ["mask", "h", "output"]
    cols = ["information", "gated", "squares", "affine", "above_gate", "beyond_squares"]
    grouped = units.groupby(keys)
    data = grouped[cols].mean()
    errors = ["se_above", "se_beyond", "se_all"]
    for key in errors:
        data[key] = (
            np.sqrt(grouped[key].apply(lambda t: (t * t).sum())) / grouped.size()
        )
    for key in cols[1:] + errors:
        data[key + "_fraction"] = data[key] / data.information
    data["resolved"] = (data.se_beyond_fraction < 0.002) & (
        data.beyond_squares > 5 * data.se_beyond
    )
    return data.reset_index()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    rows = []
    for k in range(200, 224):
        for geo, mask in CASES:
            rows.extend(design(k, geo, mask))
        print("Integrated template", k, flush=True)
    base = pd.read_csv(HERE / "affine/units.csv")
    units = pd.DataFrame(rows).merge(base, on=KEYS, validate="one_to_one")
    assert len(rows) == len(units) == len(base) == 768
    np.testing.assert_allclose(
        units.above_gate + units.beyond_squares, units.extra_context, atol=1e-9
    )
    np.testing.assert_allclose(units.se_all, units.mc_se, atol=1e-10)
    units["squares"] = units.gated + units.above_gate
    print(
        "Smallest eigenvalue spacing outside line:",
        units.query("layout!='line'").min_spacing.min(),
    )
    means = summary(units)
    print(means.round(7).to_string(index=False))
    verify_or_write(
        HERE / "scalar",
        FILES,
        {"units.csv": units, "means.csv": means, "layouts.csv": summary(units, True)},
        args.verify,
        "Fixed-design numerical upper bound on slopes measurable with respect to E[S|C]. No fitted model. Integration SE only.",
    )


if __name__ == "__main__":
    main()
