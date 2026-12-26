"""A projected vector-valued spectrum indexed by a local GNSS velocity.

The query features are unit vectors, computed without any other queries.
At zero lead the features are spatially constant. At positive leads a
Gram factor changes the local part of the innovation covariance.
"""

from dataclasses import dataclass
import numpy as np

from dependence import kernel
from lag_law import positions, RADII, lower_solve
from spectral import LEFT, RIGHT, PAIR, matrices, lift

SPEED = 5.0
LOCAL = (0, 1, 2, 3)
BROAD = 6
MODELS = ("state", "full", "transfer", "local", "neutral", "reverse", "yesterday")
FAMILY = tuple("local-" + k for k in MODELS if k != "local")


def feature(x):
    v = np.asarray(x, dtype=float)
    if v.ndim != 2 or v.shape[1] != 2 or not np.isfinite(v).all():
        raise ValueError("Expected per-site horizontal velocities")
    h = np.column_stack([v, np.full(len(v), SPEED)])
    return h / np.linalg.norm(h, axis=1, keepdims=True)


def common(u):
    u = np.asarray(u, float)
    if u.shape != (2,) or not np.isfinite(u).all() or u @ u > 1 + 1e-11:
        raise ValueError("Invalid common direction")
    return np.r_[u, np.sqrt(max(0.0, 1 - u @ u))]


def channels(b):
    return np.concatenate([np.ones((*b.shape[:-1], 1)), b], axis=-1) / np.sqrt(2)


def mixing(t):
    """Symmetric pairing between a scalar channel and two components."""
    M = np.zeros((4, 4))
    M[0, 1:3] = M[1:3, 0] = np.asarray(t)
    return M


def spectrum(x, t):
    """Normalized 28 x 28 Hermitian spectrum before query projection."""
    A, G, _ = matrices(lift(x, "state"))
    q = float(np.dot(t, t))
    return np.eye(28) + (
        (1 - q / 2) * np.kron(A, np.eye(4)) + 2j * np.kron(G, mixing(t))
    ) / (1 + q)


@dataclass
class Geometry:
    delta: np.ndarray
    radius: np.ndarray
    field: np.ndarray
    short: np.ndarray
    broad: np.ndarray


def components(q, weights):
    """Separate spatial terms with and without locally varying directions."""
    q = np.asarray(q, float)
    w = np.asarray(weights, float)
    if w.shape != (7, 8) or w.min() < 0 or np.max(w.sum(1)) > 0.99000001:
        raise ValueError("Invalid spectral weights")
    coords = positions(q)
    d = coords[None] - coords[:, None]
    r = np.linalg.norm(d, axis=-1)
    n = len(q)
    field = np.zeros((7, n, n))
    short = np.zeros((len(PAIR), n, n))
    broad = np.zeros_like(short)
    for j in (*LOCAL, BROAD):
        length = RADII[j]
        a = kernel(q, q, length, 2.5 if j == 3 else None)
        pair = np.sqrt(w[LEFT, j] * w[RIGHT, j])[:, None, None]
        if j in LOCAL:
            field += w[:, j, None, None] * a
            short += pair * (a / length)
        else:
            broad += pair * (a / length)
    return Geometry(d, r, field, short, broad)


@dataclass
class Blocks:
    spatial: np.ndarray
    radial: np.ndarray
    signed: np.ndarray
    regional: np.ndarray

    def basis(self):
        return np.stack([self.radial, self.signed + self.regional], axis=1)

    def lag(self, x, sign=1):
        if sign not in (-1, 0, 1):
            raise ValueError("Invalid local orientation intervention")
        x = np.asarray(x, float)
        assert x.shape == (21, 2)
        return (
            self.radial * x[:, 0, None, None]
            + (sign * self.signed + self.regional) * x[:, 1, None, None]
        )

    def matrix(self, x, sign=1):
        n = self.spatial.shape[1]
        C = np.empty((7, n, 7, n))
        C[np.arange(7), :, np.arange(7), :] = self.spatial
        lag = self.lag(x, sign)
        C[LEFT, :, RIGHT, :] = lag
        C[RIGHT, :, LEFT, :] = lag.transpose(0, 2, 1)
        return C.reshape(7 * n, 7 * n)


def local_blocks(S, geo, u, b):
    """b is a unit 3-vector at each positive-lead query, common across leads."""
    b = np.asarray(b, float)
    n = len(b)
    if (
        b.shape != (n, 3)
        or not np.isfinite(b).all()
        or np.any(abs((b * b).sum(1) - 1) > 1e-9)
    ):
        raise ValueError("Non-unit site features")
    region = common(u)
    assert S.shape == (7, n, n) and geo.delta.shape == (n, n, 2)
    gram = (1.0 + b @ b.T) * 0.5
    np.fill_diagonal(gram, 1.0)
    first = (1.0 + b @ region) * 0.5
    spatial = S.copy()
    spatial[1:] += geo.field[1:] * (gram - 1)
    # Distances point from the earlier (row) location to the later (column).
    inc = geo.delta
    on_left = np.einsum("ijh,ih->ij", inc, b[:, :2])
    on_right = -on_left.T
    common_dot = np.einsum("ijh,h->ij", inc, region[:2])
    radial = geo.short * gram
    signed = geo.short * ((on_left + on_right) / 3)
    early = LEFT == 0
    radial[early] = geo.short[early] * first[None, :]
    signed[early] = geo.short[early] * ((common_dot + on_right) / 3)
    radial += geo.broad
    radial *= geo.radius / 2
    regional = geo.broad * (common_dot * (2 / 3))
    return Blocks(spatial, radial, signed, regional)


def moments(blocks, xi):
    """Quadratic and linear terms per pair, for a single fitted member."""
    n = xi.shape[1]
    assert xi.shape == (7, n)
    chol = np.linalg.cholesky(blocks.spatial)
    v = np.stack([lower_solve(L, r) for L, r in zip(chol, xi)])
    features = blocks.basis()
    H = np.zeros((21, 2, 2))
    b = np.zeros((21, 2))
    for p, (i, j) in enumerate(PAIR):
        M = np.stack(
            [lower_solve(chol[j], lower_solve(chol[i], a).T).T for a in features[p]]
        )
        W = M.reshape(2, -1)
        H[p] = W @ W.T / n
        b[p] = (M @ v[j]) @ v[i] / n
    return H, b
