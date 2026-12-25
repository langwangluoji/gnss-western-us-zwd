"""Score joint laws on complete seven-hour panels and on all eligible pairs.

Development mode reads 2019 only. The evaluation driver supplies observations
from the separately released site pack. No model sees a query series.
"""

from functools import lru_cache
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from dependence import kernel, conditional, DATA
from domain import HERE, STORE, GF, read, digest, table
from likelihood import PANEL, BASIS, matrices, combine, atoms
from innovations import trajectory
from field_law import (
    geometry_laws,
    laws,
    score_parts,
    pair,
    summary_score,
    mean_variance,
)

BASE = read(HERE / "dependence_fit.json")
OPT = read(HERE / "innovation_fit.json")
METHODS = (
    "independent",
    "sites",
    "neural",
    "shrink",
    "stationary",
    "conditioned",
    "mixture",
    "fixed_geometry",
    "stationary_innovation",
    "common_ar",
    "innovation",
    *PANEL,
    "permuted",
    "ar_time",
    "pooled_time",
    "pooled_refit",
    "permuted_time",
)
FOCUS = (
    "neural",
    "sites",
    "stationary",
    "innovation",
    "stationary_innovation",
    *PANEL,
    *METHODS[-4:],
)
EDGES = np.array([0, 25, 50, 100, 150, 300, 600, 1e5], float)


def permutation(ts):
    dt = pd.DatetimeIndex(ts.astype("datetime64[h]"))
    perm = np.arange(len(ts))
    for _, ix in pd.Series(perm).groupby((dt.year * 100 + dt.month) * 100 + dt.hour):
        if len(ix) < 2:
            raise ValueError("No matched hour available.")
        v = ix.to_numpy()
        perm[v] = np.roll(v, len(v) // 2)
    assert np.array_equal(np.sort(perm), np.arange(len(perm)))
    assert (perm != np.arange(len(ts))).all()
    return perm


@lru_cache(maxsize=1)
def time_control():
    from trajectory_fit import fitted

    return fitted()


def representations(f, r, spatial, perm=None):
    base = laws(f, r, spatial, BASE["temporal_1"], perm)
    if "pooled_refit" in spatial:
        pooled = np.broadcast_to(
            np.linalg.cholesky(time_control()[0]), base["sites"][0].shape
        )
        base["ar_time"] = (base["common_ar"][0], spatial["field_ml"], None)
        base["pooled_time"] = (pooled, spatial["field_ml"], None)
        base["pooled_refit"] = (pooled, spatial["pooled_refit"], None)
        if perm is not None:
            base["permuted_time"] = (
                np.linalg.cholesky(trajectory(*perm)),
                spatial["field_ml"],
                None,
            )
    return base


def fitted_ml(time_controls=False):
    record = read(HERE / "likelihood_fit.json")
    assert tuple(record["basis"]) == BASIS
    for k, v in record["inputs"].items():
        assert v == digest(HERE / k)
    if time_controls:
        record["models"]["pooled_refit"] = time_control()[1]
    return record["models"]


def build(g, q, mask, fitted=None):
    base = BASE["models"]
    fit = OPT["models"]
    specs = {
        (r["km"], r["height"])
        for r in [*base.values(), *fit["stationary"], *fit["both"]]
        if r["km"]
    }
    mats = {
        spec: (kernel(q, q, *spec), kernel(q, g, *spec), kernel(g, g, *spec))
        for spec in specs
    }
    active, idx = np.unique(mask, axis=0, return_inverse=True)
    if fitted is not None:
        dictionary = matrices(g, q)

    @lru_cache(maxsize=24)
    def compute(k):
        out = {}
        for spec, (q0, c, r) in mats.items():
            out[spec] = (q0, conditional(q0, c, r, active[k]))
        result = geometry_laws(out, base, fit)
        if fitted is not None:
            basis = atoms(dictionary, active[k])
            result.update(combine(basis, fitted))
            if "pooled_refit" in fitted:
                weights = fitted["pooled_refit"]
                assert weights.min() >= 0 and weights.sum(1).max() <= 0.99 + 1e-9
                mix = (weights @ basis.reshape(len(BASIS), -1)).reshape(
                    7, len(q), len(q)
                )
                mix[:, np.arange(len(q)), np.arange(len(q))] = 1.0
                result["pooled_refit"] = mix
        return result

    index = idx.ravel()
    return lambda i: compute(int(index[i]))


def restrict(reps, x):
    """Spatial subsets retain singular-time laws and all within-site covariances."""
    return {k: v[:, x][:, :, x] for k, v in reps.items()}


def full(y, mu, s, f, r, spatial, perm, mask, tag, focus=None, check=False):
    m = mask.sum()
    if m < 8:
        return []
    other = (perm[0][mask], perm[1][mask]) if perm is not None else None
    reps = representations(f[mask], r[mask], restrict(spatial, mask), other)
    y, mu, s = y[mask], mu[mask], s[mask]
    error = (mu - y).mean(0)
    output = []
    for name, rep in reps.items():
        if focus and name not in focus:
            continue
        nll, logdet, quad = score_parts(y, mu, s, *rep)
        av = mean_variance(s, *rep)
        if check:
            from field_law import dense

            matrix = dense(*rep)
            chol = np.linalg.cholesky(matrix * s.ravel()[None, :] * s.ravel()[:, None])
            z = np.linalg.solve(chol, (mu - y).ravel())
            direct = (
                0.5 * np.log(2 * np.pi)
                + np.log(np.diag(chol)).mean()
                + 0.5 * (z * z).mean()
            )
            np.testing.assert_allclose(nll, direct, rtol=1.0e-9, atol=1.0e-9)
        row = dict(
            group=tag,
            model=name,
            sites=int(m),
            nll=nll,
            log_scale=logdet,
            quadratic=quad,
        )
        for h in (0, 6):
            row.update(
                {
                    f"mean_se{h}": error[h] ** 2,
                    f"mean_var{h}": av[h],
                    f"mean_cover{h}": float(
                        abs(error[h]) <= 1.6448536269514722 * av[h] ** 0.5
                    ),
                    f"mean_nll{h}": 0.5
                    * (np.log(2 * np.pi * av[h]) + error[h] ** 2 / av[h]),
                }
            )
        output.append(row)
    return output


def pair_sets(q):
    d = cdist(q[:, :2], q[:, :2]) * 1e3
    a, b = np.where(np.triu((d > 0) & (d <= 150), 1))
    same = np.arange(len(q))
    return dict(
        space0=(a, 0, b, 0),
        space6=(a, 6, b, 6),
        time=(same, 0, same, 6),
        cross=(np.r_[a, b], 0, np.r_[b, a], 6),
    )


def pairs(y, mu, s, f, r, spatial, perm, ix, observer=None):
    reps = representations(f, r, spatial, perm)
    out = []
    for name, (a, h, b, k) in ix.items():
        eligible = np.isfinite(y[a, h]) & np.isfinite(y[b, k])
        a = a[eligible]
        b = b[eligible]
        if not len(a):
            continue
        dy = y[a, h] - y[b, k]
        dm = mu[a, h] - mu[b, k]
        sa, sb = s[a, h], s[b, k]
        ua, ub = (y[a, h] - mu[a, h]) / sa, (y[b, k] - mu[b, k]) / sb
        shared = dict(
            group=name,
            pairs=len(a),
            observed=0.5 * (dy**2).mean(),
            point=0.5 * (dm**2).mean(),
            increment_mse=((dy - dm) ** 2).mean(),
            cross_product=(ua * ub).mean(),
        )
        for method, (chol, S, F) in reps.items():
            rho = pair(chol, a, h, b, k, S, F)
            stats = summary_score(ua, ub, rho, sa, sb, dy, dm)
            if observer is not None:
                observer(name, method, eligible, stats, dy, dm)
            out.append(
                dict(model=method, **shared, **{z: v.mean() for z, v in stats.items()})
            )
    return out


def summarize(df, keys, weight=None):
    vals = df.columns.difference([*keys, "issue", "seed", "layout", "idx", "pairs"])
    if weight is None:
        v = df.groupby(keys, sort=False)[vals].mean()
    else:
        # Pool valid pairs within a fitted seed. All seeds use the same mask.
        nums = df[vals].mul(df[weight], axis=0).groupby([df[k] for k in keys]).sum()
        count = df.groupby(keys)[weight].sum()
        v = nums.div(count, axis=0)
        v["pairs_per_fit"] = count / df[["seed", "layout"]].drop_duplicates().shape[0]
    v["issues_per_fit"] = (
        df.groupby(keys).size() / df[["seed", "layout"]].drop_duplicates().shape[0]
    )
    return v.reset_index()


def score(
    sample,
    Y,
    forecasts,
    layout,
    folder,
    latitude=None,
    extra=False,
    fitted=None,
    observer=None,
):
    """Write issue summaries. Inputs have identical site order and issue bins."""
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    g, q, z, t0 = [sample[x] for x in ("g", "q", "z", "ts")]
    g, q = g.astype(float), q.astype(float)
    mask = np.isfinite(z[t0 - int(sample["start"])])
    retrieve = build(g, q, mask, fitted)
    ix = pair_sets(q)
    shuffle = permutation(t0) if extra else None
    calib = np.asarray(BASE["scale"])
    t = time.monotonic()
    for seed, forecast in forecasts.items():
        label = f"{layout}_{seed}"
        file = folder / f"{label}_field.csv"
        pfile = folder / f"{label}_pairs.csv"
        if file.exists() and pfile.exists() and observer is None:
            continue
        with np.load(forecast) as v:
            means, sigma, F, R = [v[k].astype(float) for k in ("p", "s", "f", "r")]
        assert means.shape == sigma.shape == R.shape == Y.shape and F.shape == (
            *Y.shape,
            16,
        )
        field = []
        duos = []
        for i, ts in enumerate(t0):
            y, mu, s, f, r = Y[i].astype(float), means[i], sigma[i] * calib, F[i], R[i]
            perm = None if shuffle is None else (F[shuffle[i]], R[shuffle[i]])
            support = retrieve(i)
            complete = np.isfinite(y).all(-1)
            args = (y, mu, s, f, r, support, perm)
            meta = dict(idx=i, issue=int(ts), seed=seed, layout=layout)
            sub = full(*args, complete, "network")
            if extra:
                for key, inside in {
                    "south": latitude < 37.75,
                    "north": latitude >= 37.75,
                }.items():
                    sub.extend(full(*args, complete & inside, key, FOCUS))
            field.extend([{**meta, **line} for line in sub])
            watch = None if observer is None else observer(i, seed)
            duos.extend([{**meta, **line} for line in pairs(*args, ix, watch)])
            if i == 0 and complete.sum() >= 8:
                subset = np.zeros_like(complete)
                subset[np.flatnonzero(complete)[:10]] = True
                full(*args, subset, "audit", check=True)
            if (i + 1) % 400 == 0:
                print(label, i + 1, round(time.monotonic() - t, 2), flush=True)
        for dst, lst in ((file, field), (pfile, duos)):
            pd.DataFrame(lst).to_csv(
                dst, index=False, float_format="%.13g", lineterminator="\n"
            )
        print(label, len(field), len(duos), round(time.monotonic() - t, 2), flush=True)


def combined(folder, paths):
    items = []
    for tag in ("field", "pairs"):
        files = [folder / f"{p}_{tag}.csv" for p in paths]
        data = pd.concat(
            [pd.read_csv(f, dtype={"layout": str}) for f in files], ignore_index=True
        )
        assert not data.duplicated(["layout", "seed", "idx", "group", "model"]).any()
        items.append(data)
    return items


def dev(folder, fitted=None):
    c = read(GF / "tongji_v3/formal_01/contract.json")
    geo = np.load(DATA / "geometry.npz")
    ts = np.array(c["origins"])
    assert ts.min() >= 429528 and ts.max() + 6 < 438288
    start = int(np.load(DATA / "hours.npy")[0])
    y = np.load(DATA / "dev.npy", mmap_mode="r")[
        ts[:, None] + np.arange(7) - start, :, 0
    ].transpose(0, 2, 1)
    z = np.load(DATA / "train.npy", mmap_mode="r")[:, :, 0]
    paths = []
    review = read(HERE / "development_replay.json")
    for layout, idx in c["split"]["layouts"].items():
        if not layout.endswith("_0.2"):
            continue
        files = {s: STORE / "development" / f"{s}_{layout}.npz" for s in (17, 42)}
        for seed, p in files.items():
            assert digest(p) == next(
                x["data"] for x in review if x["seed"] == seed and x["layout"] == layout
            )
            paths.append(f"{layout}_{seed}")
        obs = dict(g=geo["train"][idx], q=geo["dev"], z=z[:, idx], ts=ts, start=start)
        score(obs, y, files, layout, folder, fitted=fitted)
    field, duos = combined(folder, paths)
    a = summarize(field, ["group", "model"])
    b = summarize(duos, ["group", "model"], "pairs")
    if fitted is not None:
        for frame, key in [(a, "field"), (b, "pairs")]:
            temporal = frame.model.isin(METHODS[-4:])
            if temporal.any():
                table(HERE / f"development_time_{key}.csv", frame[temporal])
                frame = frame[~temporal]
            mask = frame.model.isin(PANEL)
            assert set(frame.model[mask]) == set(PANEL)
            table(HERE / f"development_{key}.csv", frame[~mask])
            table(HERE / f"development_ml_{key}.csv", frame[mask])
    else:
        table(HERE / "development_field.csv", a)
        table(HERE / "development_pairs.csv", b)
    print(
        a[
            ["model", "nll", "log_scale", "quadratic", "mean_cover0", "mean_cover6"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--ml", action="store_true")
    parser.add_argument("--time", action="store_true")
    opts = parser.parse_args()
    if opts.time:
        dev(STORE / "development_scores_time", fitted_ml(time_controls=True))
    elif opts.ml:
        dev(STORE / "development_scores_ml", fitted_ml())
    else:
        dev(STORE / "development_scores")
