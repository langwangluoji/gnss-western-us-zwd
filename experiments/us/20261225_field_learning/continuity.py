"""Unshared uncertainty at near-coincident receivers in the western network.

The 150 positions contribute issued distributions only. Paired observations
are exclusively 2024 out-of-fold references already used in development.
"""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from domain import HERE, inputs, digest, dump, table
from catalog import PRED, SEEDS
from innovations import trajectory
from coherence import support, design, share
from coherence_issue import FILES, parameters, evidence
from conditioning import field_prior, SCALE
from assess_law import fitted_ml
from field_law import dense
from law_intervals import crps
import margin_folds as margins

PLAN = HERE / "continuity_plan.json"
UPPER = (0.05, 1.0, 5.0, 25.0, 50.0, 150.0)
CENTRAL = 1.6448536269514722


def local_fraction(L, shared):
    """Temporal mixing distributes each private innovation over future leads."""
    if not (np.isfinite(shared).all() and np.all((0 <= shared) & (shared <= 1))):
        raise ValueError("Invalid site share")
    return np.sum((L * L) * (1 - shared)[..., None, :], axis=-1)


def check_repeat(L, share0, computed):
    """Exact semivariance between distinct IDs at identical descriptors."""
    ell = np.stack([L, L])
    kernels = np.zeros((7, 2, 2))
    kernels[:, 0, 0] = kernels[:, 1, 1] = 1
    kernels[:, 0, 1] = kernels[:, 1, 0] = share0
    covariance = dense(ell, spatial=kernels)
    contrast = np.hstack([np.eye(7), -np.eye(7)])
    direct = np.diag(contrast @ covariance @ contrast.T) / 2
    np.testing.assert_allclose(direct, computed, rtol=0, atol=1e-12)
    return np.max(np.abs(direct - computed))


def summary():
    evidence()
    pars = fitted_ml()
    mass = {k: np.asarray(pars[k]).sum(1) for k in ("broad_ml", "field_ml")}
    rows = []
    errors = []
    for seed in SEEDS:
        with np.load(PRED / f"continued_{seed}.npz") as f:
            F = f["f"].astype(float)
            R = f["r"].astype(float)
            s = f["s"].astype(float) * SCALE
        with np.load(FILES / f"shares_{seed}.npz") as f:
            varying = f["combined"].astype(float)
        assert s.shape == (2676, 150, 7)
        var = s**2
        part = {"independent": np.ones_like(s), "neural": 1 - (F * F).sum(-1)}
        part.update({k: np.empty_like(s) for k in (*mass, "combined")})
        for start in range(0, len(s), 80):
            sl = slice(start, start + 80)
            L = np.linalg.cholesky(trajectory(F[sl], R[sl]))
            for key, p in {**mass, "combined": varying[sl]}.items():
                private = local_fraction(L, p)
                assert np.all((private > 0) & (private <= 1))
                part[key][sl] = private
                share0 = p if p.ndim == 1 else p[0, 0]
                errors.append(check_repeat(L[0, 0], share0, private[0, 0]))
        for key, fraction in part.items():
            for k in range(7):
                full = var[..., k]
                v = fraction[..., k] * full
                rows.append(
                    dict(
                        member=seed,
                        law=key,
                        lead=k,
                        points=v.size,
                        mean_fraction=fraction[..., k].mean(),
                        total_variance=full.mean(),
                        unshared_variance=v.mean(),
                        variance_ratio=v.mean() / full.mean(),
                        rms_unshared=np.sqrt(v.mean()),
                        contrast_rms=np.sqrt(2 * v.mean()),
                        high90=np.sqrt(np.quantile(v, 0.90)),
                    )
                )
        del F, part
    return pd.DataFrame(rows), float(max(errors))


def moments(y, mu, scale, rho, left, right, use):
    """Evaluate one law and member. The pair support is fixed by the caller."""
    obs = (y[:, left] - y[:, right])[use]
    mean = (mu[:, left] - mu[:, right])[use]
    error = obs - mean
    a, b = scale[:, left][use], scale[:, right][use]
    variance = a**2 + b**2 - 2 * a * b * rho[use]
    assert variance.min() > 0
    sd = np.sqrt(variance)
    emp = np.mean(obs**2) / 2
    trend = np.mean(mean**2) / 2
    residual = np.mean(error**2) / 2
    cross = np.mean(mean * error)
    np.testing.assert_allclose(emp, trend + residual + cross, atol=1e-10, rtol=0)
    return dict(
        observed=emp,
        point=trend,
        residual=residual,
        cross=cross,
        predicted=trend + variance.mean() / 2,
        error_rmse=np.sqrt(2 * residual),
        rms_sd=np.sqrt(variance.mean()),
        ratio=np.sqrt(2 * residual / variance.mean()),
        cover90=np.mean(np.abs(error) <= CENTRAL * sd),
        width90=(2 * CENTRAL) * sd.mean(),
        crps=crps(error, sd).mean(),
        mean_rho=rho[use].mean(),
    )


def archive():
    margins.check()
    data = inputs()
    g, z, fold, time = margins.original()
    g = g.astype("f4").astype(float)
    np.testing.assert_allclose(g, data["g"], atol=1e-7, rtol=0)
    with np.load(margins.REF) as archive:
        np.testing.assert_array_equal(archive["ts"], time)
        y = archive["y"][:, :, 0].astype(float)
        mu = archive["p"][:, :, :, 0].astype(float)
        sd = archive["s"][:, :, :, 0].astype(float) * SCALE[0]
    np.testing.assert_array_equal(y, z[time - margins.BEGIN])
    assert np.isfinite(sd).all() and np.all(sd > 0) and np.isfinite(mu).all()
    return data["refs"], g, fold, y, mu, sd


def comparison():
    names, g, fold, y, mu, sd = archive()
    groups = (
        pd.read_csv(
            HERE / "regional/western_reference_folds.csv", dtype={"station": str}
        )
        .set_index("station")
        .loc[names]
    )
    np.testing.assert_array_equal(groups.fold, fold)
    group = groups.group.to_numpy()
    i, j = np.triu_indices(len(g), 1)
    distances = cdist(g[:, :2], g[:, :2]) * 1000
    assert (fold[i[group[i] == group[j]]] == fold[j[group[i] == group[j]]]).all()
    keep = (fold[i] == fold[j]) & (
        (distances[i, j] <= UPPER[-1]) | (group[i] == group[j])
    )
    i, j = i[keep], j[keep]
    dist = distances[i, j]
    selected = np.flatnonzero(group[i] == group[j])
    assert len(selected) == 10
    ok = np.isfinite(y[:, i]) & np.isfinite(y[:, j])
    pars = fitted_ml()
    _, b, models = parameters()
    basic = {name: np.full(ok.shape, np.nan) for name in ("broad_ml", "field_ml")}
    adjusted = np.full((2, *ok.shape), np.nan)
    for f in np.unique(fold):
        targets = np.flatnonzero(fold == f)
        sel = fold[i] == f
        if not sel.any():
            continue
        left = np.searchsorted(targets, i[sel])
        right = np.searchsorted(targets, j[sel])
        pool = g[fold != f]
        q = g[targets]
        available = np.isfinite(y[:, fold != f])
        assert available.sum(1).min() >= 24
        mats = field_prior(pool, q, available, pars)
        features = support(pool, q, available)
        for t in range(len(y)):
            for key, mat in zip(basic, mats(t)):
                basic[key][t, sel] = mat[left, right]
                if t % 101 == 0:
                    H = np.eye(len(q))[left] - np.eye(len(q))[right]
                    direct = np.diag(H @ mat @ H.T)
                    np.testing.assert_allclose(direct, 2 - 2 * mat[left, right])
        for si in range(len(SEEDS)):
            # The first temporal Cholesky entry equals one.
            x = design(features, sd[si][:, targets, None])
            p = share(b[0:1], x, models["combined"][0:1])[..., 0]
            adjusted[si][:, sel] = basic["field_ml"][:, sel] * (
                np.sqrt(p[:, left] * p[:, right]) / b[0]
            )
    assert np.max(np.abs(adjusted)) < 1
    details = []
    choices = []
    for k in selected:
        key = f"{names[i[k]]}_{names[j[k]]}"
        details.append(
            dict(
                name=key,
                group=group[i[k]],
                fold=fold[i[k]],
                distance_km=dist[k],
                height_difference_m=abs(g[i[k], 2] - g[j[k], 2]) * 3000,
                issue_pairs=ok[:, k].sum(),
                exact_matches=int(np.sum(y[:, i[k]] == y[:, j[k]])),
            )
        )
        choices.append((key, np.arange(len(i)) == k))
    lo = -1
    for upper in UPPER:
        choices.append((f"to_{upper:g}_km", (dist <= upper) & (dist > lo)))
        lo = upper
    rows = []
    for key, use in choices:
        valid = ok & use[None, :]
        if not valid.any():
            continue
        eligible = valid.any(0)
        receivers = np.r_[i[eligible], j[eligible]]
        for si, seed in enumerate(SEEDS):
            laws = {
                "independent": np.zeros_like(ok, dtype=float),
                **basic,
                "combined": adjusted[si],
            }
            for name, corr in laws.items():
                result = moments(y, mu[si], sd[si], corr, i, j, valid)
                rows.append(
                    dict(
                        band=key,
                        law=name,
                        member=seed,
                        readings=valid.sum(),
                        codes=len(np.unique(receivers)),
                        pairs=eligible.sum(),
                        groups=len(np.unique(group[receivers])),
                        mean_distance_km=np.average(dist, weights=valid.sum(0)),
                        **result,
                    )
                )
    return pd.DataFrame(details), pd.DataFrame(rows)


def run():
    amplitudes, error = summary()
    pairs, scores = comparison()
    for name, result in (("shares", amplitudes), ("sites", pairs), ("scores", scores)):
        table(HERE / f"continuity_{name}.csv", result)
    sources = [
        "continuity.py",
        "conditioning.py",
        "likelihood_fit.json",
        "coherence_issued.json",
        "margin_references.json",
        "dependence_fit.json",
        "continuity_plan.json",
    ]
    dump(
        HERE / "continuity_checks.json",
        dict(
            maximum_matrix_error=error,
            inputs={name: digest(HERE / name) for name in sources},
            distinct_sites=150,
            origins=2676,
            reference_year=2024,
            close_pairs=len(pairs),
        ),
    )
    print(
        amplitudes.query("lead in [0,6]")
        .groupby(["lead", "law"])[["variance_ratio", "rms_unshared", "contrast_rms"]]
        .mean()
        .round(3)
    )
    print(pairs.to_string(index=False))
    print(
        scores[(scores.law == "field_ml") & (scores.band.str.startswith("to_"))]
        .groupby("band")[["readings", "error_rmse", "rms_sd", "ratio", "cover90"]]
        .mean()
        .round(4)
    )


if __name__ == "__main__":
    run()
