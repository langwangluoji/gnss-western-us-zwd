"""Development-only calibration of quantile grids and temporal rank templates."""

import json

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata

from transfer_setup import HERE, ROOT, REGIONS, SEED, dump, sha
from carry import YEARS, prepared, fit, trajectory
from refit import DECISION, selection
from verification import ENDPOINTS, eligibility, save_table
from probability import NAMES, GRID
from compare import windows
from forward_test import entry

PATH = ROOT / "laws"
SEEDS = (SEED, SEED + 1, SEED + 2)
LABELS = ("anchor", "projection")
FILE = PATH / "rank_laws.npz"
N = 199


def valid(y):
    return eligibility(windows(y), np.isfinite(y).sum(0), restriction="complete")[
        ..., ENDPOINTS.index("D1-90")
    ]


def inventory():
    table = []
    for region in REGIONS:
        for y in YEARS:
            for j in range(4):
                with np.load(entry(region, y, j) / "design.npz") as z:
                    mask = valid(z["y"])
                    assert len(z["origins"]) == len(mask)
                table.append(
                    dict(
                        region=region,
                        year=y,
                        fold=j,
                        sites=int(mask.any(0).sum()),
                        paths=int(mask.sum()),
                    )
                )
    d = pd.DataFrame(table)
    take = int(min(1000, d.paths.min()))
    assert take > 0 and take * len(d) >= N
    d["take"] = take
    save_table(d, "law_support", HERE)
    return d


def samples(d, info):
    rng = np.random.default_rng(SEED)
    choice = {k: d[k] for k in ["near", "long", "cycle"]}
    selected = d["selected"]
    records = {k: [] for k in LABELS}
    scales = []
    for y in YEARS:
        years = [t for t in YEARS if t != y]
        beta = fit(choice, years)
        for item in info[info.year == y].itertuples():
            f, l = prepared(item.region, y, item.fold, choice)
            mask = l.keep[..., ENDPOINTS.index("D1-90")] & l.valid.all(-1)
            # Eligibility here requires 30 complete windows rather than 30 partially observed ones.
            mask &= (mask.sum(0) >= 30)[None]
            assert mask.sum() == item.paths
            i, j = np.unravel_index(
                rng.choice(np.flatnonzero(mask), item.take, replace=False), mask.shape
            )
            scales.append(l.scale[i, j])
            for name, p in zip(LABELS, [f[0], trajectory(f, selected, beta)]):
                e = l.truth[i, j] - p[i, j]
                records[name].append(e)
        print(
            "calibration",
            y,
            "projection coefficients fit through other years",
            years,
            flush=True,
        )
    scale = np.concatenate(scales, axis=0)
    assert np.isfinite(scale).all() and scale.min() > 0
    return {k: np.concatenate(v, axis=0) for k, v in records.items()}, scale


def fit_grid(err, scale):
    assert err.shape == scale.shape and np.isfinite(err).all()
    q = []
    for i, j in NAMES.values():
        z = err[:, i - 1 : j].sum(-1, dtype="f8") / scale[:, i - 1 : j].sum(
            -1, dtype="f8"
        )
        q.append(np.quantile(z, GRID))
    arr = np.stack(q)
    assert arr.shape == (len(NAMES), N) and np.min(np.diff(arr, axis=1)) >= 0
    return arr


def rank_parameters(err):
    assert err.ndim == 2 and err.shape[1] == 90 and np.isfinite(err).all()
    p = rankdata(err, method="average", axis=0)
    z = ndtri((p - 0.5) / len(err))
    c = np.corrcoef(z, rowvar=False)
    assert np.isfinite(c).all()
    lag1 = float(np.diag(c, k=1).mean())
    late = float(c[np.triu_indices(90, 31)].mean())
    f = float(np.clip(late, 0.0, 0.95))
    r = float(np.clip((lag1 - f) / (1.0 - f), 0.0, 0.98))
    r0 = float(np.clip(lag1, 0.0, 0.98))
    return dict(lag1=lag1, late=late, f=f, r=r, r0=r0), c


def covariance(r, f, n=90):
    lag = np.arange(n)
    return f + (1 - f) * r ** np.abs(np.subtract.outer(lag, lag))


def mean_variance(r, f, n):
    k = np.arange(1, n)
    return f + (1 - f) * (n + 2.0 * np.sum((n - k) * r**k)) / (n * n)


def gaussian_paths(innovations, intercept, r, f):
    assert 0 <= r < 1 and 0 <= f <= 1
    x = innovations.copy()
    for k in range(1, x.shape[1]):
        x[:, k] = x[:, k - 1] * r + np.sqrt(1 - r * r) * innovations[:, k]
    return x * np.sqrt(1 - f) + intercept[:, None] * np.sqrt(f)


def to_ranks(x):
    return np.argsort(np.argsort(x, axis=0, kind="stable"), axis=0).astype("u1")


def templates(z, params, seeds=SEEDS):
    grid = np.arange(N, dtype="u1")
    out = {"shared": np.repeat(grid[:, None], 90, axis=1)}
    for s in seeds:
        rng = np.random.default_rng(s)
        paths = z[rng.choice(len(z), N, replace=False)]
        out["historical_" + str(s)] = to_ranks(paths)
        out["shuffled_" + str(s)] = np.stack(
            [rng.permutation(grid) for _ in range(90)], 1
        )
        e = rng.standard_normal((N, 90))
        bias = rng.standard_normal(N)
        for key, r, f in [
            ("ar", params["r0"], 0.0),
            ("floor", params["r"], params["f"]),
        ]:
            out[f"{key}_{s}"] = to_ranks(gaussian_paths(e, bias, r, f))
    for v in out.values():
        assert v.shape == (N, 90) and np.all(np.sort(v, axis=0) == grid[:, None])
    return out


def load():
    m = json.loads((HERE / "rank_law_fit.json").read_bytes())
    assert m["model"] == sha(DECISION) and m["archive"] == sha(FILE)
    with np.load(FILE) as d:
        quantile = {k: {"q": d[k]} for k in LABELS}
        ranks = {k: d[k] for k in m["templates"]}
    return quantile, ranks


def main():
    assert not FILE.exists()
    info = inventory()
    errors, sd = samples(selection(), info)
    quantiles = {k: fit_grid(u, sd) for k, u in errors.items()}
    z = errors["projection"] / sd
    pars, c = rank_parameters(z)
    ranks = templates(z, pars)
    PATH.mkdir(exist_ok=True, parents=True)
    np.savez(FILE, **quantiles, **ranks)
    rows = []
    for k in range(90):
        rows.append(
            dict(
                lag=k,
                empirical=np.diagonal(c, offset=k).mean(),
                ar=pars["r0"] ** k,
                floor=pars["f"] + (1 - pars["f"]) * pars["r"] ** k,
            )
        )
    save_table(pd.DataFrame(rows), "calibration_lags", HERE)
    mean_cal = []
    for n in [1, 7, 30, 60, 90]:
        mean_cal.append(
            dict(
                days=n,
                shuffled=1.0 / n,
                shared=1.0,
                empirical=c[:n, :n].mean(),
                ar=mean_variance(pars["r0"], 0.0, n),
                floor=mean_variance(pars["r"], pars["f"], n),
            )
        )
    save_table(pd.DataFrame(mean_cal), "calibration_variance", HERE)
    doc = dict(
        source=sha(HERE / "temporal_law.py"),
        plan=sha(HERE / "distribution_plan.json"),
        model=sha(DECISION),
        archive=sha(FILE),
        support=sha(HERE / "law_support.csv"),
        years=list(YEARS),
        paths=len(z),
        scale="target daily scale",
        templates=list(ranks),
        parameters=pars,
        labels=list(NAMES),
    )
    dump(doc, HERE / "rank_law_fit.json")
    q, r = load()
    for k, v in q.items():
        np.testing.assert_array_equal(v["q"], quantiles[k])
    print("paths", len(z), pars, flush=True)


if __name__ == "__main__":
    main()
