"""Compute the loss weights on the two original 52000-draw streams."""

import argparse
import importlib.util
from time import monotonic

import numpy as np
import pandas as pd

import error_weight as op
from domain import HERE, WORK, US, ROOT, digest, read, table, dump
from training_census import DATA, PRE

PLAN = HERE / "error_weight_plan.json"
MODEL = US / "20261215_v37_dynamics/model.py"
TRAIN = US / "20261216_v40_evolution/train.py"
CHECK = HERE / "error_weight_replay.json"
COUNT = 52000
SEEDS = (17, 42)


def load():
    files = [
        MODEL,
        TRAIN,
        DATA / "geometry.npz",
        DATA / "train.npy",
        DATA / "hours.npy",
    ]
    files.extend(PRE / f"samples_{s}.npz" for s in SEEDS)
    grp = read(WORK / "fit/lock.json")["inputs"]
    names = {k.relative_to(ROOT).as_posix(): digest(k) for k in files}
    assert all(grp[k] == v for k, v in names.items())
    for path in [
        PLAN,
        HERE / "error_weight.py",
        HERE / "error_weight_train.py",
        HERE / "sampling_counts.csv",
    ]:
        names[path.relative_to(ROOT).as_posix()] = digest(path)
    q = np.load(DATA / "geometry.npz")["train"]
    first = np.load(DATA / "hours.npy")[0]
    ok = np.isfinite(np.load(DATA / "train.npy", mmap_mode="r")[:, :, 0])
    assert q.dtype == np.float32
    return q, first, ok, names


def data(seed, first, ok, n=COUNT):
    with np.load(PRE / f"samples_{seed}.npz") as archive:
        tick = archive["issues"][:n] - first
        q = archive["query"][:n]
    good = ok[(tick[:, None] + np.arange(7))[:, :, None], q[:, None, :]]
    if n == COUNT:
        stats = pd.read_csv(HERE / "sampling_counts.csv").set_index(["seed", "steps"])
        assert good.sum() == stats.loc[(seed, n // 2), "valid"]
    return q, good


def replay(write):
    """Use the unmodified archived objective on CPU, including both orientations."""
    import torch as t

    spec = importlib.util.spec_from_file_location("loss_model", MODEL)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    q, first, ok, names = load()
    eq = op.weights(q)
    pos = t.tensor(q[:, :2])
    km = (pos[:, None] - pos[None, :]).norm(dim=-1) * 1000
    actual = (((km > 0) & (km <= 150)) / (1 + (km / 50) ** 2)).numpy()
    assert np.array_equal(actual > 0, eq > 0)
    delta = float(np.abs(eq - actual).max())
    assert delta < 2e-6
    rng = np.random.default_rng(254163)
    loss = gradient = 0.0
    for seed in SEEDS:
        take, good = data(seed, first, ok)
        for idx in rng.choice(len(take), 64, replace=False):
            ids = take[idx]
            z = t.from_numpy(q[ids]).unsqueeze(0)
            e = rng.normal(size=(7, len(ids)))
            x = t.tensor(e.T[None], dtype=t.double, requires_grad=True)
            y = t.tensor(np.where(good[idx], 0.0, np.nan).T[None], dtype=t.double)
            value = old.objective(x, None, y, z, "111")
            value.backward()
            mat = op.curvature(eq[ids[:, None], ids[None, :]], good[idx])
            a = np.einsum("lij,lj->li", mat, e) / max(1, good[idx].sum())
            loss = max(loss, abs(float(value.detach()) - (e * a).sum()))
            gradient = max(gradient, float(np.abs(2 * a - x.grad.numpy()[0].T).max()))
    print("pair weights", delta, "objective", loss, "gradient", gradient)
    assert loss < 5e-7 and gradient < 1e-7
    rec = dict(
        inputs=names,
        pair_max=delta,
        loss_max=float(loss),
        gradient_max=gradient,
        draws=128,
        torch=str(t.__version__),
        device="cpu",
    )
    if write:
        dump(CHECK, rec)


def summary(x):
    v = np.asarray(x)
    p = np.quantile(v, [0, 0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0])
    return dict(
        n=len(v),
        mean=v.mean(),
        **dict(
            zip(
                [
                    "minimum",
                    "p05",
                    "p25",
                    "median",
                    "p75",
                    "p90",
                    "p95",
                    "p99",
                    "maximum",
                ],
                p,
            )
        ),
    )


def stratified(q, obs, degree, mult):
    xy = q[obs]
    elev = xy[:, 2] * 3000
    rough = xy[:, 5] * 500
    coast = xy[:, 7] * 500
    slope = 10 * np.linalg.norm(xy[:, 3:5], axis=1)
    rows = []
    for label, value, cuts in [
        ("neighbours", degree, [0.5, 1.5, 3.5, 7.5]),
        ("elevation_m", elev, [250, 750, 1500]),
        ("local_sd_m", rough, [100, 300, 600]),
        ("coast_km", coast, [50, 200]),
        ("grade_percent", slope, [1, 2, 5]),
    ]:
        cuts = np.asarray(cuts)
        v = np.searchsorted(cuts, value, side="right")
        for i in range(len(cuts) + 1):
            use = v == i
            if np.any(use):
                rows.append(
                    dict(
                        variable=label,
                        low=cuts[i - 1] if i else np.nan,
                        high=cuts[i] if i < len(cuts) else np.nan,
                        labels=use.sum(),
                        fraction=use.mean(),
                        zero_degree=(degree[use] == 0).mean(),
                        avg_degree=degree[use].mean(),
                        mean_diagonal=mult[use].mean(),
                        mean_extra=mult[use].mean() - 1,
                        over_two=(mult[use] > 2).mean(),
                    )
                )
    return rows


def measure(q, first, ok, seed, n):
    ts = monotonic()
    weights = op.weights(q)
    a, valid = data(seed, first, ok, n)
    rows = []
    spectra = []
    saved = {}
    for j in range(0, n, 128):
        ids = a[j : j + 128]
        w = weights[ids[:, :, None], ids[:, None, :]]
        d = op.draw(w, valid[j : j + 128])
        for key, value in d.items():
            saved.setdefault(key, []).append(value)
        if j % 12800 == 0:
            print("replay", seed, j, round(monotonic() - ts, 1), flush=True)
    detail = {k: np.concatenate(v) for k, v in saved.items() if not np.isscalar(v[0])}
    obs = np.broadcast_to(a[:, None, :], valid.shape)[valid]
    degree = detail["degree"]
    diag = detail["diagonal"]
    strata = stratified(q, obs, degree, diag)
    eig = detail["spectrum"]
    assert len(eig) == int(valid.sum()) == len(obs)
    assert np.array_equal(diag == 1, degree == 0)
    nonempty = detail["n"] > 0
    m = detail["n"][nonempty]
    tr = detail["trace"][nonempty]
    ss = detail["frobenius2"][nonempty]
    for name, x in [
        ("valid_coordinates", m),
        ("pair_mass", detail["mass"][nonempty]),
        ("diagonal", diag),
        ("degree", degree),
        ("eigen", eig),
        ("trace_mean", tr / m),
        ("max_eigen", detail["maximum"][nonempty]),
        ("effective_share", tr**2 / (ss * m)),
    ]:
        rows.append(dict(metric=name, **summary(x)))
    for tag, x in [("diagonal", diag), ("eigen", eig)]:
        group = op.bins(x)
        for band, label in enumerate(op.BANDS):
            selected = group == band
            val = x[selected]
            spectra.append(
                dict(
                    metric=tag,
                    band=label,
                    n=len(val),
                    fraction=len(val) / len(x),
                    curvature=val.sum() / x.sum(),
                    additional=(val - 1).sum() / (x - 1).sum(),
                )
            )
    info = dict(
        draws=n,
        valid=len(eig),
        empty=int((~nonempty).sum()),
        floor_nonempty=int(((detail["mass"] < 1) & nonempty).sum()),
        isolated=int((degree == 0).sum()),
        nullity=int((eig < 1 + op.TOL).sum()),
        eigendecompositions=int(sum(saved["distinct"])),
        max_trace_error=max(saved["trace_gap"]),
        max_energy_error=max(saved["squared_gap"]),
    )
    print(seed, info, flush=True)
    return rows, spectra, strata, info


def main(test):
    q, first, ok, names = load()
    if not test:
        assert read(CHECK)["inputs"] == names
    doc = {"inputs": names}
    files = {k: [] for k in ("training", "bands", "groups")}
    for s in SEEDS:
        *alist, info = measure(q, first, ok, s, 640 if test else COUNT)
        doc[str(s)] = info
        for key, records in zip(files, alist):
            files[key].extend(dict(seed=s, **entry) for entry in records)
    if not test:
        for key, records in files.items():
            table(HERE / f"error_weight_{key}.csv", pd.DataFrame(records))
        dump(HERE / "error_weight_design.json", doc)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    p.add_argument("--torch", action="store_true")
    opt = p.parse_args()
    if opt.torch:
        replay(not opt.test)
    else:
        main(opt.test)
