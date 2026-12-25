"""Split a frozen snapshot rerun into its zero, even and odd responses.

Units are mm. The projection is in the space of update functions over
reflection pairs. It need not improve the prediction of wet delay.
"""

import numpy as np

from domain import HERE, STORE

PLAN = HERE / "snapshot_plan.json"
INDEX = HERE / "snapshot_issued.json"
HOME = STORE / "snapshot"
PARTS = ("offset", "curve", "odd")
MEANS = ("prior", "current", "field", "centred", "odd")


def path(name, seed):
    return HOME / f"{name}_{seed}.npz"


def reports(values, expected):
    if values.shape != expected.shape or not np.isfinite(expected).all():
        raise ValueError("Candidate prediction mismatch")
    if np.isinf(values).any():
        raise ValueError("Infinite measurements")
    seen = np.isfinite(values)
    if not seen.any(axis=1).all():
        raise ValueError("No reported observations")
    centre = np.where(seen, expected, np.nan)
    reflected = 2.0 * centre.astype(float) - values.astype(float)
    # This is a perturbation of the model input, not an observation for QC.
    return centre.astype(values.dtype), reflected.astype(values.dtype)


def describe_reports(x):
    seen = np.isfinite(x)
    invalid = seen & ((x < 0) | (x > 700))
    return dict(
        available=int(seen.sum()),
        outside=int(invalid.sum()),
        affected=int(invalid.any(1).sum()),
        below=int((x < 0).sum()),
        minimum=float(x[seen].min()),
        maximum=float(x[seen].max()),
    )


def split(prior, current, centre, reflected):
    if not (prior.shape == current.shape == centre.shape == reflected.shape):
        raise ValueError("Misaligned reruns")
    return {
        "offset": centre - prior,
        "curve": 0.5 * (current + reflected) - centre,
        "odd": 0.5 * (current - reflected),
    }


def assemble(prior, current, field, centre, reflected):
    c = split(prior, current, centre, reflected)
    np.testing.assert_allclose(sum(c.values()), current - prior, rtol=1e-12, atol=1e-11)
    mu = dict(
        prior=prior,
        current=current,
        field=field,
        centred=prior + (current - centre),
        odd=prior + c["odd"],
    )
    return mu, c


def risk(y, estimates, components):
    """Symmetric split of each off-diagonal quadratic term."""
    err = {k: y - a for k, a in estimates.items()}
    data = {k: e**2 for k, e in err.items()}
    multiplier = err["current"] + err["prior"]
    part = {"share_" + k: multiplier * v for k, v in components.items()}
    gain = data["prior"] - data["current"]
    np.testing.assert_allclose(
        sum(part.values()), gain, rtol=5e-12, atol=5e-10, equal_nan=True
    )
    return dict(**data, **part, gain=gain)


def design(mu, comp, sd):
    """Summaries over all registered requests, before verification masking."""
    if set(mu) != set(MEANS) or set(comp) != set(PARTS):
        raise ValueError("Unexpected fields")
    cols = {}
    for j, p in enumerate(PARTS):
        a = comp[p]
        cols["mean_" + p] = a
        cols["ms_" + p] = a**2
        for q in PARTS[j + 1 :]:
            cols["twice_" + p + "_" + q] = 2 * a * comp[q]
    for key, a in mu.items():
        cols["sq_to_field_" + key] = (a - mu["field"]) ** 2
        cols["sq_to_prior_" + key] = (a - mu["prior"]) ** 2
    for key, a in sd.items():
        cols["variance_" + key] = a**2
    out = {k: v.mean((0, 1)) for k, v in cols.items()}
    tot = sum(v for k, v in out.items() if k.startswith(("ms_", "twice_")))
    np.testing.assert_allclose(tot, out["sq_to_prior_current"], atol=1e-9, rtol=0)
    return out
