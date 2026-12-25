"""Pre-issue network-thinning variances, independent of any verifying data.

Uses the same CPU predictions for all 17 layouts. All positions are retained
when restricting a covariance law to currently observed query pairs later.
"""

from time import monotonic
import numpy as np

import thinning as plan
from thin_scores import SCALE, ENTRY, packets, SEEDS
from forecast_pairs import geometry, cached, METHODS
from likelihood import matrices, atoms, combine
from assess_law import fitted_ml
from domain import HERE, digest, read, dump, inputs

RULE = HERE / "information_plan.json"
MANIFEST = HERE / "information_issue.json"
VAR = plan.HOME / "variances"


def nested(data):
    ix, sub, _ = plan.sample(data)
    for p in plan.TYPES:
        for j in range(plan.N):
            small, medium = [sub[f"{p}_{n}_{j}"] for n in plan.SIZES]
            assert (small <= medium).all()
            assert small.sum() == 48 and medium.sum() == 96
    return ix, dict(full=np.ones(len(data["g"]), bool), **sub)


def pairs(q):
    left, right, d, _ = geometry(q)
    ok = (d > 0) & (d <= 150.0)
    return left[ok], right[ok], ok


def variance(sd, left, right, corr):
    if (sd <= 0).any() or (np.abs(corr) >= 1).any():
        raise ValueError("Invalid scale or nonsingular correlation required")
    a, b = sd[..., left], sd[..., right]
    return a * a + b * b - 2.0 * a * b * corr


def conditioned(mats, fitted, active, left, right):
    """Compute only required off-diagonal entries. Verify by dense evaluation."""
    w = np.asarray(fitted["field_ml"], dtype=float)[0]
    assert w.min() >= 0 and w.sum() <= 0.99 + 1e-9
    states, order = np.unique(active, axis=0, return_inverse=True)
    out = np.empty((len(states), len(left)))
    for i, state in enumerate(states):
        k = atoms(mats, state)
        out[i] = w @ k[:, left, right]
        if i == 0 or i == len(states) - 1:
            dense = combine(k, fitted)["field_ml"][0]
            np.testing.assert_allclose(out[i], dense[left, right], atol=1e-12, rtol=0)
            np.linalg.cholesky(dense)
    return out[order.reshape(-1)], len(states)


def check_variances(s, left, right, rho, q, mats, fitted, active):
    v = variance(s, left, right, rho)
    assert v.min() > 0 and np.isfinite(v).all()
    diff = np.eye(len(q))[left] - np.eye(len(q))[right]
    for t in (0, len(s) // 2, len(s) - 1):
        dense = combine(atoms(mats, active[t]), fitted)["field_ml"][0]
        cov = s[t, :, None] * dense * s[t, None, :]
        dense_v = ((diff @ cov) * diff).sum(1)
        np.testing.assert_allclose(v[t], dense_v, rtol=1e-11, atol=1e-12)
    return v


def sources():
    return {
        f.name: digest(f)
        for f in (
            RULE,
            HERE / "information_issue.py",
            SCALE,
            ENTRY,
            plan.REG,
            HERE / "likelihood_fit.json",
            HERE / "likelihood.py",
            HERE / "dependence.py",
            HERE / "forecast_pairs.py",
        )
    }


def evidence(inventory=False):
    if inventory and not MANIFEST.exists():
        return {"pending": MANIFEST.name}
    info = read(MANIFEST)
    assert sources() == info["sources"]
    data = inputs()
    ix, layouts = nested(data)
    i, j, _ = pairs(data["q"])
    assert info["pairs"] == len(i)
    assert info["issues"] == len(ix)
    assert set(info["arrays"]) == set(layouts)
    for key in layouts:
        f = VAR / (key + ".npz")
        assert digest(f) == info["arrays"][key]["sha256"]
        with np.load(f) as a:
            np.testing.assert_array_equal(a["ix"], ix)
            np.testing.assert_array_equal(a["left"], i)
            np.testing.assert_array_equal(a["right"], j)
            np.testing.assert_array_equal(a["mask"], layouts[key])
            for seed in SEEDS:
                v = a[f"v{seed}"]
                assert (
                    v.shape == (len(ix), len(i))
                    and (v > 0).all()
                    and np.isfinite(v).all()
                )
    return dict(
        index=digest(MANIFEST), issues=len(ix), pairs=len(i), packets=len(layouts)
    )


def issue():
    plan.open_plan()
    plan.check()
    start = monotonic()
    import thin_scores

    thin_scores.evidence()
    data = inputs()
    ix, layouts = nested(data)
    g, q = data["g"].astype(float), data["q"].astype(float)
    left, right, ok = pairs(q)
    base = np.isfinite(data["z"][data["ts"][ix] - int(data["start"])])
    mats = matrices(g, q)
    fitted = fitted_ml()
    info = dict(sources=sources(), pairs=len(left), issues=len(ix), arrays={})
    for key, mask in layouts.items():
        active = base & mask
        assert active.sum(1).min() >= 24
        corr, n = conditioned(mats, fitted, active, left, right)
        fields = dict(ix=ix, left=left, right=right, mask=mask)
        for tag, seed, p, s in packets(key, ix):
            if tag != "continued":
                continue
            v = check_variances(s[..., 0], left, right, corr, q, mats, fitted, active)
            fields[f"v{seed}"] = v
            if key == "full":
                prev = cached(seed)
                saved = prev[ix, 0, METHODS.index("field_ml")][:, ok]
                gap = np.abs(saved - corr).max()
                assert gap <= 5e-8
                info["full_correlation_max"] = float(gap)
        file = VAR / (key + ".npz")
        h = plan.arrays(file, **fields)
        info["arrays"][key] = dict(sha256=h, distinct=int(n))
        print(key, n, h[:12], round(monotonic() - start, 2), flush=True)
    dump(MANIFEST, info)
    print(evidence())


if __name__ == "__main__":
    issue()
