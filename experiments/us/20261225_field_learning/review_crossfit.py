"""Time-separated calibration diagnostics for fixed development replays only.

Use the complement of each chronological half and purge overlapping input-forecast
intervals. The early-to-late experiment is forward, the other retrospective.
No scale, dictionary coefficients, neural weights or layout masks from a scored
issue enter that fold's calibration. The dictionary and architecture themselves
were previously studied on 2019. Fit means are never recalculated.
"""

import argparse
from time import monotonic
import numpy as np
import pandas as pd
from dev_statistics import dev_data
from dependence import DATA
from domain import HERE, STORE, GF, read, digest, table, dump
from innovations import trajectory
from likelihood import optimize, matrices, atoms, BASIS
from field_law import score_parts, mean_variance

Z90 = 1.6448536269514722
NAMES = ("local_ml", "support_ml", "broad_ml", "field_ml")


def split(ts):
    """Purge any shared hour, counting both input and target endpoints."""
    ts = np.asarray(ts)
    assert np.all(np.diff(ts) > 0) and len(ts) % 2 == 0
    early, late = np.split(np.arange(len(ts)), 2)
    for lab, x, y in [("forward", early, late), ("reverse", late, early)]:
        dist = np.abs(ts[x, None] - ts[y][None])
        fit = x[dist.min(1) > 336 + 6]
        assert len(fit) and np.abs(ts[fit, None] - ts[y][None]).min() > 342
        yield lab, fit, y


def replay():
    ts, q, y, labels = dev_data()
    q = q.astype(float)
    cfg = read(GF / "tongji_v3/formal_01/contract.json")
    pos = ts - int(np.load(DATA / "hours.npy")[0])
    train = np.load(DATA / "train.npy", mmap_mode="r")
    geo = np.load(DATA / "geometry.npz")
    data = {}
    sources = read(HERE / "development_replay.json")
    for item in sources:
        key, seed = item["layout"], item["seed"]
        path = STORE / "development" / f"{seed}_{key}.npz"
        assert digest(path) == item["data"] and key in labels
        ids = cfg["split"]["layouts"][key]
        assert len(ids) == 182 and set(ids) <= set(cfg["split"]["fit"])
        if key not in data:
            data[key] = (
                geo["train"][ids].astype(float),
                np.isfinite(train[pos[:, None], ids, 0]),
                {},
            )
        with np.load(path) as b:
            f, r, s, p = (b[k].astype(float) for k in ("f", "r", "s", "p"))
        assert np.isfinite(p).all() and np.all(s > 0)
        L = np.linalg.cholesky(trajectory(f, r))
        data[key][2][seed] = (p, s, L, f, r)
    assert len(data) == 3 and all(set(k[2]) == {17, 42} for k in data.values())
    return ts, q, y.astype(float), data


def scale_for(data, y, fit):
    values = np.stack(
        [
            (y[fit] - p[fit]) / s[fit]
            for g, a, bank in data.values()
            for p, s, L, f, r in bank.values()
        ]
    )
    return np.sqrt(np.nanmean(values**2, axis=(0, 1, 2)))


def training(q, y, data, fit, scale):
    for g, active, bank in data.values():
        m = matrices(g, q)
        for i in fit:
            mask = np.isfinite(y[i]).all(1)
            assert mask.sum() >= 8
            w = atoms(m, active[i])[:, mask][:, :, mask]
            n = mask.sum()
            w[:, np.arange(n), np.arange(n)] = 0
            stacked = []
            for p, s, L, f, r in bank.values():
                b = (y[i, mask] - p[i, mask]) / (s[i, mask] * scale)
                stacked.append(np.linalg.solve(L[i, mask], b[..., None])[..., 0])
            yield (
                np.ascontiguousarray(w.reshape(len(BASIS), -1)),
                np.stack(stacked, axis=-1),
            )


def weights_from_frame(frame):
    return {
        name: frame[frame.family == name].sort_values("lead")[list(BASIS)].to_numpy()
        for name in NAMES
    }


def estimate(dataset, lab):
    rows = []
    start = monotonic()
    for k in range(7):
        for name in NAMES:
            outcomes = [
                optimize(dataset, k, name, a)
                for a in range(1 + int(name == "field_ml"))
            ]
            rows.append(dict(fold=lab, **min(outcomes, key=lambda v: v["objective"])))
            print(
                lab,
                k,
                name,
                round(rows[-1]["objective"], 5),
                round(monotonic() - start, 2),
                flush=True,
            )
    return pd.DataFrame(rows)


def evaluate(q, y, data, idx, scale, weights, lab):
    for layout, (g, active, bank) in data.items():
        m = matrices(g, q)
        for i in idx:
            mask = np.isfinite(y[i]).all(1)
            yy = y[i, mask]
            n = len(yy)
            assert n >= 8
            w = atoms(m, active[i])[:, mask][:, :, mask].reshape(len(BASIS), -1)
            spatial = {key: (v @ w).reshape(7, n, n) for key, v in weights.items()}
            for cov in spatial.values():
                cov[:, np.arange(n), np.arange(n)] = 1.0
            for seed, (p, s, L, f, r) in bank.items():
                mu, sig = p[i, mask], s[i, mask] * scale
                err = (yy - mu).mean(0)
                local = np.linalg.cholesky(
                    trajectory(f[i, mask], r[i, mask], local=True)
                )
                models = {
                    "sites": (L[i, mask], None, None),
                    "neural": (local, None, f[i, mask]),
                }
                models.update(
                    {key: (L[i, mask], v, None) for key, v in spatial.items()}
                )
                for name, law in models.items():
                    nll = score_parts(yy, mu, sig, *law)[0]
                    var = mean_variance(sig, *law)
                    assert np.all(var > 0)
                    half = Z90 * np.sqrt(var)
                    out = dict(
                        fold=lab,
                        layout=layout,
                        issue_index=int(i),
                        seed=seed,
                        model=name,
                        nll=nll,
                        sites=n,
                    )
                    for k in [0, 6]:
                        out[f"coverage{k}"] = float(abs(err[k]) <= half[k])
                        out[f"width{k}"] = 2 * half[k]
                        out[f"interval_score{k}"] = 2 * half[k] + 20 * max(
                            abs(err[k]) - half[k], 0
                        )
                        out[f"mean_se{k}"] = err[k] ** 2
                    yield out


def main(write=False, smoke=False):
    ts, q, y, data = replay()
    assert len(ts) == 180
    records = []
    fits = []
    checks = {}
    for lab, fit, idx in split(ts):
        if smoke:
            fit = fit[:4]
            idx = idx[:2]
        scale = scale_for(data, y, fit)
        checks[lab] = dict(
            scale=scale.tolist(),
            calibration=len(fit),
            assessment=len(idx),
            calibration_hours=ts[fit].tolist(),
            scored_hours=ts[idx].tolist(),
            closest_issue_gap_h=int(np.abs(ts[fit, None] - ts[idx][None]).min()),
        )
        panel = list(training(q, y, data, fit, scale))
        print("calibration", lab, len(panel), scale, flush=True)
        if smoke:
            weights = {key: np.eye(7, len(BASIS)) * 0.25 for key in NAMES}
        else:
            frame = estimate(panel, lab)
            fits.append(frame)
            weights = weights_from_frame(frame)
        del panel
        records.extend(evaluate(q, y, data, idx, scale, weights, lab))
        if smoke:
            break
    raw = pd.DataFrame(records)
    grp = ["fold", "layout", "seed", "issue_index"]
    assert (raw.groupby(grp).size() == 6).all() and np.isfinite(raw.nll).all()
    for k in [0, 6]:
        assert (raw.groupby(grp)[f"mean_se{k}"].nunique() == 1).all()
    cols = [s for s in raw.columns if s not in (*grp, "model")]
    agg = raw.groupby(["fold", "model"])[cols].mean().reset_index()
    print(
        agg[
            [
                "fold",
                "model",
                "nll",
                "coverage0",
                "coverage6",
                "width6",
                "interval_score6",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    if smoke:
        return
    assert len(raw) == 6480 and raw.issue_index.nunique() == 180
    if write:
        table(HERE / "review_crossfit_scores.csv", agg)
        table(HERE / "review_crossfit_weights.csv", pd.concat(fits, ignore_index=True))
        dump(
            HERE / "review_crossfit_check.json",
            dict(
                folds=checks,
                panels=len(raw) // 6,
                inputs={
                    k: digest(HERE / k)
                    for k in (
                        "development_replay.json",
                        "likelihood.py",
                        "field_law.py",
                        "innovations.py",
                        "review_crossfit.py",
                        "dev_statistics.py",
                    )
                },
            ),
        )


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--write", action="store_true")
    arg.add_argument("--smoke", action="store_true")
    opt = arg.parse_args()
    main(opt.write, opt.smoke)
