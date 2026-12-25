"""Sampling maps of ZWD on a fixed land grid. No observational fields read."""

import numpy as np
from scipy.linalg import cholesky
from coherence import adjust
from innovations import trajectory


def colour(unit, lower):
    # unit [lead,site,draw], lower [site,lead,lead] in chronological order
    return np.einsum("ihk,kid->ihd", lower, unit, optimize=True)


def sample(f, r, S, fraction, b, unit, common):
    """Use common normal variates for couplings, not draws as independent data."""
    L = np.linalg.cholesky(trajectory(f, r))
    neural = np.linalg.cholesky(trajectory(f, r, local=True))
    original = colour(unit, neural) + np.einsum("ihk,kd->ihd", f, common, optimize=True)
    independent = colour(unit, L)
    local = np.empty_like(unit)
    variable = np.empty_like(unit)
    for k in range(len(S)):
        local[k] = cholesky(S[k], lower=True, check_finite=True) @ unit[k]
        G = adjust(S[k], fraction[:, k], b[k])
        variable[k] = cholesky(G, lower=True, check_finite=True) @ unit[k]
    return dict(
        neural=original,
        independent=independent,
        field_ml=colour(local, L),
        combined=colour(variable, L),
    )
