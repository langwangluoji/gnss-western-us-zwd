"""Receive all current reports and reforecast at the same verification hours."""

import argparse
from time import monotonic
import numpy as np
import torch as t

from domain import HERE, WORK, STORE, read, dump, digest, inputs
from predict import load
from assess_law import fitted_ml
from spectral_fit import parameters
import thinning
from next_hour import (
    history,
    same_lag,
    different_lags,
    assimilate,
    PLAN,
    HOME,
    MODES,
    SOURCES,
    SCALE,
)

BS = 4


@t.no_grad()
def forward(model, data, ix, mode):
    q = data["q"]
    if mode == "prior":
        q = np.concatenate((q, data["g"]))
    g = t.as_tensor(data["g"], dtype=t.float32).expand(BS, -1, -1)
    sites = t.as_tensor(q, dtype=t.float32).expand(BS, -1, -1)
    active = t.ones(g.shape[:2], dtype=t.bool)
    output = []
    for b in np.pad(ix, (0, -len(ix) % BS), mode="edge").reshape(-1, BS):
        h = data["ts"][b]
        x = history(data["z"], h - data["start"], mode)
        clock = t.tensor(h, dtype=t.long) - int(mode == "prior")
        m, _, (s, r, f) = model(
            t.as_tensor(x, dtype=t.float32), g, sites, active, clock
        )
        row = (m * 45 + 80, s, f, r)
        output.append(row if mode == "prior" else row[:2])
    arr = [t.cat(a)[: len(ix)].numpy() for a in zip(*output)]
    assert arr[0].shape == (len(ix), len(q), 7)
    assert all(np.isfinite(a).all() for a in arr) and arr[1].min() > 0
    return arr


def packet(data, model, ix, fresh, sync, asynchronous):
    n = len(data["q"])
    bank = np.empty((len(MODES), 2, len(ix), n, 6), dtype="float64")
    # Check every current forecast and then use the original packet exactly.
    a, b = forward(model, data, ix, "fresh")
    with np.load(fresh) as v:
        gaps = []
        for item, name in ((a, "p"), (b, "s")):
            gaps.append(float(np.max(abs(item - v[name][: len(ix)]))))
        assert max(gaps) < 0.001, gaps
        bank[-1] = v["p"][: len(ix), :, :6], v["s"][: len(ix), :, :6] * SCALE[:6]
    c, d = forward(model, data, ix, "clock")
    bank[-2] = c[:, :, :6], d[:, :, :6] * SCALE[:6]
    mean, s, f, rho = forward(model, data, ix, "prior")
    mean, sd = mean.astype(float), s * SCALE
    bank[0] = mean[:, :n, 1:], sd[:, :n, 1:]
    pos = data["ts"][ix] - data["start"]
    active = np.isfinite(data["z"][pos - 1])
    now = data["z"][pos].astype(float)
    assert np.isfinite(now).any(1).all()
    for j in range(len(ix)):
        for tag, m, v in assimilate(
            mean[j],
            sd[j],
            f[j].astype(float),
            rho[j].astype(float),
            now[j],
            sync(active[j]),
            asynchronous,
        ):
            bank[MODES.index(tag), :, j] = m, v
    assert np.isfinite(bank).all() and bank[:, 1].min() > 0
    assert (bank[1:-2, 1] <= bank[0, 1] + 1e-11).all()
    for method, (pred, sd0) in zip(MODES, bank):
        print(
            method,
            "motion",
            np.sqrt(((pred - bank[0, 0]) ** 2).mean((0, 1)))[[0, 5]].round(4),
            "variance",
            (sd0**2).mean((0, 1))[[0, 5]].round(4),
            flush=True,
        )
    return (
        dict(
            forecast=bank,
            ix=ix,
            ts=data["ts"][ix],
            names=data["names"],
            refs=data["refs"],
            reference_mean=mean[:, n:, 1],
            reference_sd=sd[:, n:, 1],
        ),
        dict(
            replay_max_mean=gaps[0],
            replay_max_sd=gaps[1],
            min_sd=float(bank[:, 1].min()),
        ),
    )


def run(args):
    thinning.open_plan()
    thinning.check()
    data = inputs()
    ix = thinning.sample(data)[0]
    assert len(ix) == 669
    if args.smoke:
        ix = ix[:12]
    g, q = data["g"].astype(float), data["q"].astype(float)
    fit = fitted_ml()
    sync = same_lag(g, q, fit)
    async_part = different_lags(q, g, np.array(fit["field_ml"]), parameters()["full"])
    for seed in args.seeds:
        fresh = thinning.HOME / "full" / "cpu" / f"continued_{seed}.npz"
        mark = read(fresh.with_suffix(".json"))
        assert mark["values"] == digest(fresh)
        model, weights = load("continued", seed, "cpu")
        assert weights == mark["weights"]
        dest = HOME / f"continued_{seed}.npz"
        label = dest.with_suffix(".json")
        rec = dict(
            seed=seed,
            model="continued",
            weights=weights,
            network=mark["values"],
            rule=digest(PLAN),
            core=digest(WORK / "core/wet_field.py"),
            batch=BS,
            backend="cpu",
            torch=str(t.__version__),
            reference=digest(STORE / "references.npz"),
            sources={k: digest(HERE / k) for k in SOURCES},
        )
        if not args.smoke and label.exists():
            old = read(label)
            assert all(old[k] == v for k, v in rec.items()) and old["file"] == digest(
                dest
            )
            continue
        start = monotonic()
        values, fields = packet(data, model, ix, fresh, sync, async_part)
        print(seed, round(monotonic() - start, 3), fields, flush=True)
        if args.smoke:
            return
        sha = thinning.arrays(dest, **values)
        dump(label, dict(rec, diagnostics=fields, file=sha))
        del values


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, choices=[17, 42], default=[17, 42])
    p.add_argument("--smoke", action="store_true")
    run(p.parse_args())
