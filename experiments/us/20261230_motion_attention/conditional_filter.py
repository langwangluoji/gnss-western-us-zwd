"""Population projections of the update due to a subset of the observations."""

import argparse
import numpy as np
import pandas as pd
from scipy.linalg import cholesky, eigh, solve_triangular
from scipy.optimize import nnls

from cubic import right
from posterior_integral import quadrature
from response_geometry import residual
from training_moments import filters, verify_or_write
from world import HERE, CASES, GAPS, VELOCITY, blocks, layout

DEST = HERE / "filter"
FILES = (
    "conditional_filter_design.json",
    "conditional_filter.py",
    "response/linear_units.csv",
    "integral/innovation_units.csv",
    "response_geometry.py",
    "training_moments.py",
    "world.py",
    "posterior_integral.py",
    "cubic.py",
)
NAMES = [
    "information",
    "nested",
    "baseline_gain",
    "full_response",
    "nonnegative",
    "fixed",
    "gated",
    "gap_fixed",
    "extra_gate",
    "gap_gated",
]


def weights(a, order):
    """Columns: scalar and each diagonal moment in the mean-whitened basis.
    Rows: E[(1-g^2) g^j (1, y_i^2)] for j = 0, 1, 2, g = E[S|C].
    """
    if np.max(np.abs(a)) >= 1:
        raise ValueError("singular context component")
    if not np.any(a):
        return np.outer([1.0, 0.0, 0.0], np.ones(len(a) + 1))
    x, w = quadrature(order)
    b = np.exp(np.log1p(-a * a).sum() / 4)
    r = 1 - 2j * x[:, None] * a
    cf = np.exp(-1j * x * np.arctanh(a).sum() - 0.5 * np.log(r).sum(1))
    scalar = 2 * b * w * cf / np.cosh(np.pi * x)
    basis = np.stack((np.ones_like(x), -2j * x, 0.5 - 2 * x * x))
    moments = np.column_stack((np.ones_like(x), (1 - a * a) / r))
    return ((basis * scalar) @ moments).real


def context_moments(cs, bs, ts):
    """Average conditional covariance and its first two sign-weighted versions.

    cs are the two context covariances. bs link all outputs [X,Z] to that
    context. ts are the two marginal covariances of [X,Z].
    """
    c, b, t = (sum(q) / 2 for q in (cs, bs, ts))
    a, e = eigh((cs[0] - cs[1]) / 2, c)
    q = weights(a, 96)
    err = np.abs(q - weights(a, 56)).max()
    assert err < 1e-10
    d1, d2 = [h @ e for h in bs]
    l1, l2 = d1 / (1 + a), d2 / (1 - a)
    r1, r2 = ts[0] - l1 @ d1.T, ts[1] - l2 @ d2.T
    mean, delta, diff = (r1 + r2) / 2, (r1 - r2) / 2, (l1 - l2) / 2
    p = np.array([1.0, 0.0, 1 - q[0, 0], -q[1, 0]])
    result = []
    for j in range(3):
        h = mean * p[j] + delta * p[j + 1] + (diff * q[j, 1:]) @ diff.T
        result.append((h + h.T) / 2)
    lin = t - right(b, c) @ b.T
    return result, (lin + lin.T) / 2, err


def partition(cs, bs, ts, shared):
    # The same observation order is used for both directions.
    keep = ~shared
    c = [v[shared][:, shared] for v in cs]
    b = [
        np.vstack((v[:, shared], s[keep][:, shared]))
        for s, v in zip(cs, bs, strict=True)
    ]
    t = [
        np.block([[w, v[:, keep]], [v[:, keep].T, s[keep][:, keep]]])
        for s, v, w in zip(cs, bs, ts, strict=True)
    ]
    return c, b, t


def positive_gain(b, c):
    """Projection onto nonnegative matrices. A relaxation of convex raw-value reads."""
    root = cholesky(c, lower=True)
    t = solve_triangular(root, b.T, lower=True).T
    w = np.stack([nnls(root.T, x)[0] for x in t])
    grad = w @ c - b
    kkt = max(-np.min(w), -np.min(grad), np.max(abs(w * grad)))
    assert kkt < 1e-8
    return b @ w.T + w @ b.T - w @ c @ w.T, kkt


def projections(ms, lin, full):
    n = len(full)
    m, g, g2 = ms
    c, b = m[n:, n:], m[:n, n:]
    fc, fb = lin[n:, n:], lin[:n, n:]
    f = right(fb, fc)
    common = m[:n, :n]
    nested = f @ fb.T
    linear_response = f @ b.T + b @ f.T - f @ c @ f.T
    surrogate = lin - m
    gain = (
        f @ surrogate[:n, n:].T + surrogate[:n, n:] @ f.T - f @ surrogate[n:, n:] @ f.T
    )
    np.testing.assert_allclose(nested - gain, linear_response, atol=1e-9)
    fixed = right(b, c) @ b.T
    pos, kkt = positive_gain(b, c)
    if not np.any(g2[n:, n:]):
        assert np.max(np.abs(g)) < 1e-10
        gated = fixed.copy()
    else:
        gate_c = np.block([[c, g[n:, n:]], [g[n:, n:], g2[n:, n:]]])
        gate_b = np.hstack((b, g[:n, n:]))
        gated = right(gate_b, gate_c) @ gate_b.T
    info = common - full
    for v in (info, nested, fixed - linear_response, gated - fixed, info - gated):
        assert np.linalg.eigvalsh((v + v.T) / 2).min() > -1e-8
    assert np.min(pos.diagonal()) >= -1e-9
    assert np.max((pos - fixed).diagonal()) < 1e-9
    return dict(
        information=info,
        nested=nested,
        baseline_gain=gain,
        full_response=linear_response,
        nonnegative=pos,
        fixed=fixed,
        gated=gated,
        gap_fixed=info - fixed,
        extra_gate=gated - fixed,
        gap_gated=info - gated,
    ), kkt


def design(k, geo, gap):
    grid = layout(k, geo, gap)
    shared = layout(k, geo, GAPS[1 - GAPS.index(gap)]).mask[grid.mask]
    assert shared.sum() == 100 and len(shared) == 132
    cs, bs, ts = zip(*(blocks(grid, s * VELOCITY) for s in (1, -1)), strict=True)
    ms, lin, err = context_moments(*partition(cs, bs, ts, shared))
    full = residual(cs, bs, ts)
    rules, kkt = projections(ms, lin, full)
    rows = []
    for h, output, t in filters():
        z = {label: np.trace(t @ v @ t.T) / len(t) for label, v in rules.items()}
        if output == "pair":
            # A difference of positive point responses need not be positive.
            z["nonnegative"] = np.nan
        if geo == "line":
            np.testing.assert_allclose(
                [z["fixed"], z["full_response"], z["gated"]],
                z["information"],
                atol=1e-9,
            )
        rows.append(
            dict(
                template=k,
                layout=geo,
                mask=gap,
                output=output,
                h=h,
                shared=np.trace(t @ ms[0][:56, :56] @ t.T) / len(t),
                gap_orders=err,
                kkt=kkt,
            )
            | z
        )
    return rows


def evaluate():
    frame = pd.DataFrame(
        [r for k in range(200, 224) for geo, gap in CASES for r in design(k, geo, gap)]
    )
    keys = ["template", "layout", "mask", "output", "h"]
    ref = pd.read_csv(HERE / "response/linear_units.csv").query("method=='linear'")
    base = pd.read_csv(HERE / "integral/innovation_units.csv").rename(
        columns={"target": "output"}
    )
    for other in (ref, base):
        joined = frame.merge(other, on=keys, validate="one_to_one")
        assert len(joined) == len(frame) == len(other) == 768
        for name in ("information", "shared"):
            np.testing.assert_allclose(
                joined[name + "_x"], joined[name + "_y"], atol=1e-9, rtol=1e-9
            )
        if "useful" in joined:
            np.testing.assert_allclose(
                joined["useful"], joined["full_response"], atol=1e-9, rtol=1e-9
            )
    return frame


def summarize(frame, split=False):
    keys = (["layout"] if split else []) + ["mask", "output", "h"]
    mean = frame.groupby(keys, as_index=False)[NAMES].mean()
    for label in NAMES[1:]:
        mean[label + "_fraction"] = mean[label] / mean.information.where(
            mean.information > 0
        )
    return mean


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    frame = evaluate()
    means = summarize(frame)
    tables = {
        "units.csv": frame,
        "means.csv": means,
        "layouts.csv": summarize(frame, True),
    }
    print(means.query("output=='point'").round(6).to_string(index=False))
    print(
        "largest order and KKT discrepancies", frame.gap_orders.max(), frame.kkt.max()
    )
    verify_or_write(
        DEST,
        FILES,
        tables,
        args.verify,
        "Exact known-law response projections for the two original report masks. "
        "The gate sees common measurements only. Free matrices per geometry and mask. "
        "Nonnegative point response weights are unnormalized, no such restriction on differences.",
    )


if __name__ == "__main__":
    main()
