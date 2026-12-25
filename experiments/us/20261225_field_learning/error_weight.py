"""Curvature of the point and increment objectives on a masked spatial graph.

Draw-specific degrees are normalised jointly over seven leads, as in the
original trainer. No target values, model parameters or dates are required.
"""

import numpy as np

BANDS = ("constant", "mild", "intermediate", "high")
TOL = 1e-8


def bins(eigen):
    v = np.asarray(eigen)
    if np.any(v < 1 - TOL) or not np.isfinite(v).all():
        raise ValueError("Invalid curvature")
    return np.searchsorted(np.array([1.0, 1.5, 2.0]) + TOL, v, side="left")


def weights(positions):
    """Use the float32 projected-coordinate distance convention of training."""
    xy = np.asarray(positions, dtype="f4")[:, :2]
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        raise ValueError("Invalid geometry")
    distance = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1) * np.float32(1000)
    w = ((distance > 0) & (distance <= 150)) / (
        np.float32(1) + (distance / np.float32(50)) ** 2
    )
    return np.asarray(w, dtype=np.float64)


def curvature(w, valid):
    """Return K for each lead. Excluded entries have an all-zero row."""
    ok = np.asarray(valid, bool)
    if ok.ndim != 2 or w.shape != (ok.shape[1],) * 2:
        raise ValueError("Use a lead by receiver mask")
    edges = w * ok[:, :, None] * ok[:, None, :]
    d = edges.sum(-1)
    laplace = d[:, :, None] * np.eye(ok.shape[1]) - edges
    return (
        ok[:, :, None] * np.eye(ok.shape[1])
        + (0.5 * ok.sum() / max(1.0, d.sum())) * laplace
    )


def direct(w, error, valid):
    """Return point risk and unscaled weighted squared increment error."""
    good = np.asarray(valid, bool)
    e = np.where(good, error, 0.0)
    mask = w * good[:, :, None] * good[:, None, :]
    norm = max(1.0, mask.sum())
    return (e**2).sum() / max(1, good.sum()), (
        mask * (e[:, :, None] - e[:, None, :]) ** 2
    ).sum() / norm


def draw(w, good):
    """Return per-draw and per-coordinate statistics in batches.

    The repeated lead masks of a draw share a normaliser. Reuse the
    eigenvalues of an immediately preceding identical block.
    """
    good = np.asarray(good, bool)
    B, L, N = good.shape
    if w.shape != (B, N, N):
        raise ValueError("Expected one spatial weight matrix per draw")
    deg = (good @ w) * good
    mass = deg.sum((1, 2))
    count = good.sum((1, 2))
    scale = 0.5 * count / np.maximum(1, mass)
    diag = good + scale[:, None, None] * deg
    new = np.ones((B, L), bool)
    new[:, 1:] = (good[:, 1:] != good[:, :-1]).any(-1)
    i, k = np.nonzero(new)
    use = good[i, k]
    mat = -w[i] * scale[i, None, None] * use[:, :, None] * use[:, None, :]
    index = np.arange(N)
    mat[:, index, index] = diag[i, k]
    eig = np.linalg.eigvalsh(mat)
    eigen = eig[(new.ravel().cumsum() - 1)].reshape(B, L, N)
    # Missing labels add zero eigenvalues, valid eigenvalues are >=1.
    kept = eigen > 0.5
    if not np.array_equal(kept.sum(-1), good.sum(-1)):
        raise ValueError("Lost labels")
    energy = diag.sum((1, 2))
    trace = count + scale * mass
    err = max(np.max(np.abs(trace - eigen.sum((1, 2)))), np.max(np.abs(trace - energy)))
    if err > 1e-8:
        raise ValueError("Trace mismatch")
    ss = (
        np.sum((w[i] * use[:, :, None] * use[:, None, :]) ** 2, axis=(1, 2))
        * scale[i] ** 2
    )
    full = (diag**2).sum((1, 2)) + ss[new.ravel().cumsum() - 1].reshape(B, L).sum(1)
    err2 = np.max(np.abs((eigen**2).sum((1, 2)) - full))
    if err2 > 1e-7:
        raise ValueError("Frobenius mismatch")
    degree = ((good @ (w > 0).astype(float)) * good).astype(int)
    flat = eigen[kept]
    if np.any(flat < 1 - TOL):
        raise ValueError("A multiplier was too small")
    return dict(
        diagonal=diag[good],
        degree=degree[good],
        spectrum=flat,
        mass=mass,
        n=count,
        trace=trace,
        frobenius2=full,
        maximum=eigen.max((1, 2)),
        distinct=len(i),
        trace_gap=float(err),
        squared_gap=float(err2),
    )
