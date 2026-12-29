"""All affine reads of exclusive reports with arbitrary context dependence.

Only the outer expectation over common reports is simulated. Conditional means,
covariances, oracle coefficients and the comparator projection use the known law.
"""

import argparse

import numpy as np
import pandas as pd
from scipy.linalg import eigh

from conditional_filter import context_moments, partition
from cubic import right
from response_geometry import residual
from training_moments import filters, verify_or_write
from world import HERE, CASES, GAPS, VELOCITY, layout, blocks

FILES = (
    "affine_design.json",
    "affine_ceiling.py",
    "filter/units.csv",
    "conditional_filter.py",
    "posterior_integral.py",
    "response_geometry.py",
    "training_moments.py",
    "cubic.py",
    "world.py",
    "protocol.json",
)
KEYS = ["template", "layout", "mask", "h", "output"]


def scalar_optimum(moments, n):
    """Optimal slopes multiplying Z and g(C) Z, after conditional centering."""
    m, g, h = moments
    v, b = m[n:, n:], m[:n, n:]
    if not np.any(h[n:, n:]):
        w = right(b, v)
        return w, np.zeros_like(w), w @ b.T
    v = np.block([[v, g[n:, n:]], [g[n:, n:], h[n:, n:]]])
    b = np.hstack((b, g[:n, n:]))
    w = right(b, v)
    return (*np.hsplit(w, 2), w @ b.T)


class Context:
    """Cache one design. Coordinates of Z simultaneously diagonalize both
    within-component conditional covariances. X contains all targets of interest.
    """

    def __init__(self, cs, bs, ts, n):
        self.chol = [np.linalg.cholesky(c) for c in cs]
        inv = [right(np.eye(len(c)), c) for c in cs]
        self.offset = (
            np.log(self.chol[1].diagonal() / self.chol[0].diagonal()).sum() / 2
        )
        self.quadratic = (inv[1] - inv[0]) / 4
        slopes = [right(b, c) for b, c in zip(bs, cs, strict=True)]
        a, b = [t - f @ r.T for t, f, r in zip(ts, slopes, bs, strict=True)]
        self.v, e = eigh((a[n:, n:] - b[n:, n:]) / 2, (a[n:, n:] + b[n:, n:]) / 2)
        assert np.abs(self.v).max() < 1
        self.p0 = (a[:n, n:] + b[:n, n:]) @ e / 2
        self.p1 = (a[:n, n:] - b[:n, n:]) @ e / 2
        d = (slopes[0] - slopes[1]) / 2
        self.dx = d[:n].T
        self.dz = d[n:].T @ e
        m, _, _ = context_moments(cs, bs, ts)
        self.common = m[0][:n, :n]
        w0, w1, self.gated = scalar_optimum(m, n)
        self.w0, self.w1 = [np.linalg.solve(e, w.T).T for w in (w0, w1)]
        # Coefficients of the elementwise square of P_g - W_g V_g.
        f = self.p0 - self.w0
        j = self.p1 - self.w0 * self.v - self.w1
        k = -self.w1 * self.v
        self.square = [
            (f * f).T,
            (2 * f * j).T,
            (j * j + 2 * f * k).T,
            (2 * j * k).T,
            (k * k).T,
        ]

    def improvement(self, y):
        """Per-coordinate conditional risk decrease vs. the scalar-gated optimum."""
        g = np.tanh(self.offset + ((y @ self.quadratic) * y).sum(1, keepdims=True))
        delta = 1 - g * g
        x, z = y @ self.dx, y @ self.dz
        inv = 1 / (1 + g * self.v)
        # Cov(Z|C)=diag(1+g*v)+delta*z*z'. Apply the rank-one inverse.
        out = inv @ self.square[-1]
        for coeff in self.square[-2::-1]:
            out = out * g + inv @ coeff
        zi = z * inv
        u = x - z @ self.w0.T - g * (z @ self.w1.T)
        b = x - zi @ self.p0.T - g * (zi @ self.p1.T)
        out += delta * (u * u - b * b / (1 + delta * (z * zi).sum(1, keepdims=True)))
        assert np.isfinite(out).all() and out.min() > -1e-8
        return out


def design(k, geo, gap):
    grid = layout(k, geo, gap)
    keep = layout(k, geo, GAPS[1 - GAPS.index(gap)]).mask[grid.mask]
    assert keep.sum() == 100 and len(keep) == 132
    cs, bs, ts = zip(*(blocks(grid, s * VELOCITY) for s in (1, -1)), strict=True)
    ops = list(filters())
    t = np.vstack([r[2] for r in ops])
    bs = [t @ b for b in bs]
    ts = [t @ w @ t.T for w in ts]
    sys = Context(*partition(cs, bs, ts, keep), len(t))
    info = (sys.common - residual(cs, bs, ts)).diagonal()
    rng = np.random.default_rng([274093, k, CASES.index((geo, gap))])
    count = 128 if geo == "line" else 32768
    batches = []
    for start in range(0, count, 2048):
        y = rng.standard_normal((min(2048, count - start), 100))
        batches.append(sum(sys.improvement(y @ root.T) for root in sys.chol) / 2)
    all_gains = np.vstack(batches)
    rows = []
    start = 0
    for h, output, transform in ops:
        sl = slice(start, start + len(transform))
        start += len(transform)
        v = all_gains[:, sl].mean(1)
        i = info[sl].mean()
        gated = sys.gated.diagonal()[sl].mean()
        if geo == "line":
            assert np.max(np.abs(v)) < 1e-9 and abs(i - gated) < 1e-9
            v = np.zeros_like(v)
        gain = v.mean()
        se = v.std(ddof=1) / np.sqrt(len(v))
        rows.append(
            dict(
                template=k,
                layout=geo,
                mask=gap,
                h=h,
                output=output,
                information=i,
                gated=gated,
                extra_context=gain,
                affine=gated + gain,
                nonlinear=i - gated - gain,
                mc_se=se,
            )
        )
    return rows


def summary(data, split=False):
    by = (["layout"] if split else []) + ["mask", "h", "output"]
    out = (
        data.groupby(by, as_index=False)
        .mean(numeric_only=True)
        .drop(columns=["template"])
    )
    g = data.groupby(by)
    out["mc_se"] = (
        np.sqrt(g.mc_se.apply(lambda x: (x * x).sum()).values) / g.size().values
    )
    for key in ("gated", "extra_context", "affine", "nonlinear", "mc_se"):
        out[key + "_fraction"] = out[key] / out.information
    out["imprecise"] = out.mc_se_fraction > 0.002
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    units = pd.DataFrame(
        [row for k in range(200, 224) for key in CASES for row in design(k, *key)]
    )
    oracle = pd.read_csv(HERE / "filter/units.csv")
    matched = units.merge(oracle, on=KEYS, validate="one_to_one")
    assert len(matched) == len(oracle) == len(units) == 768
    for key in ("information", "gated"):
        np.testing.assert_allclose(
            matched[key + "_x"], matched[key + "_y"], atol=1e-9, rtol=1e-9
        )
    means = summary(units)
    print(means.round(7).to_string(index=False))
    verify_or_write(
        HERE / "affine",
        FILES,
        {"units.csv": units, "means.csv": means, "layouts.csv": summary(units, True)},
        args.verify,
        "Known-law projections on fixed synthetic designs. Monte Carlo SE for outer integration only. No fitting or GNSS inference.",
    )


if __name__ == "__main__":
    main()
