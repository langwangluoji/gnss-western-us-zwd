"""Order of observed changes in physical millimetres.

Unlike a test based on the innovations, this calculation starts with two
differences of the original delays. All quantities are defined on a pair.
The forecast mean and covariance operators can be computed before verification.
"""

import numpy as np
from domain import STORE, HERE
from spectral import LEFT, RIGHT
from local_direction import common, feature

PLAN = HERE / "lead_order_plan.json"
INDEX = HERE / "lead_order_issued.json"
BASE = STORE / "lead_order"
WINDOWS = ("touching", "separate")
AXES = ("current", "older", "permuted", "normal", "regional")
LAWS = ("parent", "state", "local", "neutral", "opposite")
PREDICTIONS = ("mean", "stop", "reverse", *LAWS)
FAMILY = ("current", "current-older", "current-permuted", "loss_local-neutral")


def path(seed):
    return BASE / f"products_{seed}.npz"


def unit(x):
    v = np.asarray(x, dtype=float)
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(length > 0, length, 1.0)


def increments(x):
    """Both windows use the final array axis for time within an issue."""
    v = np.asarray(x, dtype=float)
    if v.shape[-1] != 7:
        raise ValueError("Seven ordered times required")
    a = v[..., [3, 2]] - v[..., :1]
    b = v[..., 6:] - v[..., [3, 4]]
    return a, b


def determinant(x, i, j):
    a, b = increments(x)
    p = (a[..., i, :] * b[..., j, :] - b[..., i, :] * a[..., j, :]) / 2
    e = a**2 + b**2
    return p, (e[..., i, :] + e[..., j, :]) / 4


def directions(i, j, d, v, u, shuffle):
    """[issue, pair, direction]. The common clock permutation is retrospective."""
    r = unit(d)
    q = unit(v)
    mid = (q[:, i] + q[:, j]) * 0.5
    c, old = np.einsum("tpkd,pd->ktp", mid, r)
    orth = np.einsum("tpd,pd->tp", mid[:, :, 0], np.c_[r[:, 1], -r[:, 0]])
    return np.stack((c, old, c[shuffle], orth, u @ r.T), axis=-1)


def product_coefficients(L, i, j):
    """Coefficients of the 7x7 cross-site innovation matrix for E[D]."""
    a, b = increments(L.swapaxes(-1, -2))
    return 0.5 * (
        np.einsum("ipk,iqk->ipqk", a[i], b[j]) - np.einsum("ipk,iqk->ipqk", b[i], a[j])
    )


class PairMix:
    """Read both spatial directions of the lag blocks without a dense joint matrix."""

    def __init__(self, geo, i, j):
        self.i, self.j = i, j
        self.d = geo.delta[i, j]
        self.half = geo.radius[i, j][None] * 0.5
        self.field = geo.field[:, i, j]
        self.short = geo.short[:, i, j]
        self.wide = geo.broad[:, i, j]

    def apply(self, L, S, u, v, state, local):
        """Return [pair, window, law]. L is already in physical units."""
        i, j = self.i, self.j
        W = product_coefficients(L, i, j)
        W0 = W[:, np.arange(7), np.arange(7)]
        upper = W[:, LEFT, RIGHT]
        lower = W[:, RIGHT, LEFT]

        def project(w, a):
            return np.einsum("plk,lp->pk", w, a)

        same = S[:, i, j]
        regional_dot = self.d @ u
        base = project(W0, same)
        all_r = (self.short + self.wide) * self.half
        all_d = (self.short + self.wide) * (2 / 3) * regional_dot[None]
        state_score = (
            base
            + project(upper + lower, all_r * state[:, :1])
            + project(upper - lower, all_d * state[:, 1:])
        )

        # A pair may have different directions at the two ends. At lead 0
        # substitute the regional direction at the earlier end, whichever it is.
        b = feature(v)
        z = common(u)
        gram = (1 + (b[i] * b[j]).sum(-1)) / 2
        dot_i = (self.d * b[i, :2]).sum(-1)
        dot_j = (self.d * b[j, :2]).sum(-1)
        extra = (gram - 1) * self.field
        extra[0] = 0
        diag = base + project(W0, extra)
        early = LEFT == 0
        even_ab = self.short * gram
        even_ba = even_ab.copy()
        even_ab[early] = self.short[early] * ((1 + b[j] @ z) / 2)
        even_ba[early] = self.short[early] * ((1 + b[i] @ z) / 2)
        broad = (2 / 3) * self.wide * regional_dot * local[:, 1:]
        p = self.half * local[:, :1]
        no_sign = (
            diag
            + project(upper, p * (even_ab + self.wide) + broad)
            + project(lower, p * (even_ba + self.wide) - broad)
        )
        odd_ab = self.short * (dot_i + dot_j)
        odd_ba = odd_ab.copy()
        odd_ab[early] = self.short[early] * (regional_dot + dot_j)
        odd_ba[early] = self.short[early] * (regional_dot + dot_i)
        s = local[:, 1:] / 3
        odd = project(upper, odd_ab * s) - project(lower, odd_ba * s)
        return np.stack((base, state_score, no_sign + odd, no_sign, no_sign - odd), -1)
