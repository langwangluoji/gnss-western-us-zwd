"""Partition a spatial vector into a mean, three grouped projections and a residual.

Every operator here depends only on the receiver geometry. Squared errors are
allocated on the observed vector support, with the same stations at both leads.
"""

from itertools import permutations
import numpy as np

LEADS = (0, 6)
GROUPS = ((0, 1), (2,), (3, 4, 5, 6, 7))
NAMES = ("mean", "horizontal", "height", "terrain", "remainder", "contrast", "all")
TOL = 1e-10


def operators(q):
    """Return seven symmetric matrices and ranks for the eight column subsets."""
    x = np.asarray(q, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 8 or not np.isfinite(x).all() or len(x) < 2:
        raise ValueError("Expected at least two rows of eight static descriptors")
    n = len(x)
    # Subtracting an anchor first maps a constant column exactly to zero.
    z = x - x[0]
    z -= z.mean(0)
    norm = np.linalg.norm(z, axis=0)
    z /= np.where(norm > 0, norm, 1)
    p = np.empty((8, n, n))
    p[0] = 1 / n
    ranks = [1]
    for mask in range(1, 8):
        cols = [c for i, g in enumerate(GROUPS) if mask & (1 << i) for c in g]
        u, s, _ = np.linalg.svd(z[:, cols], full_matrices=False)
        basis = u[:, s > TOL * s[0]]
        p[mask] = p[0] + basis @ basis.T
        ranks.append(1 + basis.shape[1])
    a = np.zeros((len(NAMES), n, n))
    a[0] = p[0]
    for order in permutations(range(3)):
        before = 0
        for j in order:
            after = before | (1 << j)
            a[1 + j] += (p[after] - p[before]) / 6
            before = after
    a[-1] = np.eye(n)
    a[4] = a[-1] - p[7]
    a[5] = a[-1] - p[0]
    return a, ranks


def check_sum(v, atol=1e-8):
    """The five shares add to the total, the last four to the centred total."""
    np.testing.assert_allclose(v[..., :5].sum(-1), v[..., -1], atol=atol, rtol=1e-11)
    np.testing.assert_allclose(v[..., 1:5].sum(-1), v[..., -2], atol=atol, rtol=1e-11)


def energy(a, y, mu):
    """y[site, lead], mu[member, site, lead] -> [member, lead, term, direction]."""
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    if mu.ndim != 3 or y.shape != mu.shape[1:] or a.shape[1:] != (len(y), len(y)):
        raise ValueError("Geometry, observations and predictions do not align")
    if not np.isfinite(y).all() or not np.isfinite(mu).all():
        raise ValueError("Select complete rows before scoring the field")
    n = len(y)
    error = y[None] - mu

    def apply(x):
        # Sort columns by member then by lead for a single matrix product.
        xx = x.transpose(1, 0, 2).reshape(n, -1)
        ax = a @ xx
        return ax.reshape(len(a), n, len(x), y.shape[1]).transpose(2, 1, 3, 0)

    def dot(x, az):
        return np.einsum("mnh,mnhk->mhk", x, az) / n

    obs = dot(y[None], apply(y[None]))
    pred = dot(mu, apply(mu))
    ae = apply(error)
    loss = dot(error, ae)
    cross = 2 * dot(mu, ae)
    out = np.stack([np.broadcast_to(obs, pred.shape), pred, loss, cross], axis=-2)
    if np.min(out[..., :3, :]) < -1e-7:
        raise ArithmeticError("Negative energy of a positive operator")
    if not np.allclose(pred + loss + cross, obs, rtol=1e-11, atol=1e-8):
        raise ArithmeticError("Energy decomposition failed")
    if not np.allclose(loss[..., 0], error.mean(1) ** 2, rtol=1e-11, atol=1e-8):
        raise ArithmeticError("Mean error identity failed")
    return out


def select_pairs(index, full_n):
    """Locations in the upper-triangular archive of the full station list."""
    index = np.asarray(index, dtype=int)
    if index.min() < 0 or index.max() >= full_n or np.any(np.diff(index) <= 0):
        raise ValueError("Need distinct, ordered original receiver indices")
    u, v = np.triu_indices(len(index), 1)
    i, j = index[u], index[v]
    positions = i * full_n - i * (i + 1) // 2 + j - i - 1
    return u, v, positions


def trace_scores(a, s, rho, u, v):
    """Expected energy per site for independent and correlated residuals.

    s is [receiver, lead]. rho is [lead, law, upper_triangle] in (u, v)
    order. The first output row is the diagonal law at the same scales.
    """
    s = np.asarray(s, dtype=float)
    rho = np.asarray(rho, dtype=float)
    if (
        s.ndim != 2
        or a.shape[1:] != (len(s), len(s))
        or rho.ndim != 3
        or rho.shape[0] != s.shape[1]
        or rho.shape[2] != len(s) * (len(s) - 1) // 2
        or len(u) != len(v)
        or len(u) != rho.shape[2]
        or not np.isfinite(s).all()
        or s.min() <= 0
        or not np.isfinite(rho).all()
        or np.max(np.abs(rho)) > 1
    ):
        raise ValueError("Invalid marginal scales or pair correlations")
    diagonal = s.T**2 @ np.diagonal(a, axis1=1, axis2=2).T / len(s)
    cross = rho * (s[u] * s[v]).T[:, None]
    off_diagonal = (cross @ a[:, u, v].T) * (2 / len(s))
    out = np.concatenate(
        [diagonal[None], diagonal[None] + off_diagonal.transpose(1, 0, 2)], axis=0
    )
    if np.min(out) < -1e-6 or not np.allclose(out[..., -1], (s**2).mean(0)):
        raise ArithmeticError("Invalid trace or marginal variances")
    return out
