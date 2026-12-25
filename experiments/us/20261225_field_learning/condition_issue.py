"""Issue and store the conditional updates, CPU only. No target data reader."""

import argparse
import time
import numpy as np
import torch as t

from domain import HERE, STORE, WORK, read, dump, digest, inputs
from predict import load
from assess_law import fitted_ml
from spectral_fit import parameters
import thinning
from conditioning import (
    HOME,
    PLAN,
    MODES,
    SCALE,
    layout,
    history,
    directional,
    field_prior,
    update,
)

BS = 4


@t.no_grad()
def forward(model, data, ix, first, nxt, mode):
    q = data["q"]
    if mode == "prior":
        q = np.vstack([q, data["g"][nxt]])
    g = t.as_tensor(data["g"], dtype=t.float32).expand(BS, -1, -1)
    query = t.as_tensor(q, dtype=t.float32).expand(BS, -1, -1)
    active = t.ones(g.shape[:2], dtype=t.bool)
    output = []
    for batch in np.pad(ix, (0, -len(ix) % BS), mode="edge").reshape(-1, BS):
        h = data["ts"][batch]
        x = history(data["z"], h - data["start"], first, nxt, mode)
        m, _, (s, r, f) = model(
            t.as_tensor(x, dtype=t.float32), g, query, active, t.tensor(h, dtype=t.long)
        )
        out = (m * 45 + 80, s, f, r)
        output.append(out if mode == "prior" else out[:2])
    result = [t.cat(x)[: len(ix)].numpy() for x in zip(*output)]
    assert result[0].shape == (len(ix), len(q), 7)
    assert result[1].min() > 0 and all(np.isfinite(x).all() for x in result)
    return result


def one(data, model, seed, name, ix, first, nxt, weights, pars):
    n = len(data["q"])
    sparse = thinning.HOME / name / "cpu" / f"continued_{seed}.npz"
    mark = read(sparse.with_suffix(".json"))
    assert mark["values"] == digest(sparse) and mark["weights"] == weights
    mean, sd, phi, rho = forward(model, data, ix, first, nxt, "prior")
    with np.load(sparse) as old:
        assert np.array_equal(
            data["ts"][ix], data["ts"][thinning.sample(data)[0][: len(ix)]]
        )
        gaps = [
            float(abs(full[:, :n] - old[k][: len(ix)]).max())
            for full, k in ((mean, "p"), (sd, "s"))
        ]
        assert max(gaps) < 0.001, gaps
        # Use exactly the published sparse means and standard deviations for Q.
        mean[:, :n] = old["p"][: len(ix)]
        sd[:, :n] = old["s"][: len(ix)]
    mean = mean.astype(float)
    sd = sd * SCALE
    bank = np.empty((len(MODES), 2, len(ix), n, 7), dtype="float64")
    bank[0] = mean[:, :n], sd[:, :n]
    for mode in ("current", "history"):
        m, s = forward(model, data, ix, first, nxt, mode)
        bank[MODES.index(mode)] = m, s * SCALE
    now = data["z"][data["ts"][ix] - data["start"]].astype(float)
    submitted = now[:, nxt]
    mask = np.isfinite(now[:, first])
    assert mask.sum(1).min() >= 24 and np.isfinite(submitted).any(1).all()
    q = np.vstack([data["q"], data["g"][nxt]]).astype(float)
    fitted, x = pars
    get = field_prior(data["g"][first].astype(float), q, mask, fitted)
    dirs = directional(q, n, np.asarray(fitted["field_ml"]), x)
    for i in range(len(ix)):
        states = update(
            mean[i],
            sd[i],
            phi[i].astype(float),
            rho[i].astype(float),
            submitted[i],
            get(i),
            dirs,
        )
        for key, vals in states.items():
            bank[MODES.index(key), :, i] = vals
    assert np.isfinite(bank).all() and bank[:, 1].min() > 0
    contrast = bank[:, 0] - bank[0, 0]
    variance = np.square(bank[:, 1])
    assert np.all(variance[1:-2] <= variance[0] + 1e-12)
    result = dict(
        largest_mean_diff_mm=gaps[0],
        largest_sd_diff_mm=gaps[1],
        slots=len(nxt),
        minimum=int(np.isfinite(submitted).sum(1).min()),
        maximum=int(np.isfinite(submitted).sum(1).max()),
        mean_count=float(np.isfinite(submitted).sum(1).mean()),
        smallest_sd_mm=float(bank[:, 1].min()),
        largest_sd_mm=float(bank[:, 1].max()),
        sparse=mark["values"],
    )
    for j, tag in enumerate(MODES):
        print(
            name,
            seed,
            tag,
            "RMS change",
            np.round(np.sqrt((contrast[j] ** 2).mean((0, 1)))[[0, 6]], 4),
            "mean variance",
            np.round(variance[j].mean((0, 1))[[0, 6]], 4),
            flush=True,
        )
    return bank, result


def main(args):
    thinning.open_plan()
    thinning.check()
    raw = inputs()
    pars = fitted_ml(), parameters()["full"]
    for seed in args.seeds:
        model, weights = load("continued", seed, "cpu")
        for name, ix, first, nxt in layout(raw):
            dest = HOME / f"{name}_{seed}.npz"
            receipt = dest.with_suffix(".json")
            rec = dict(
                seed=seed,
                layout=name,
                weights=weights,
                model="continued",
                rule=digest(PLAN),
                core=digest(WORK / "core/wet_field.py"),
                reference=digest(STORE / "references.npz"),
                batch=BS,
                backend="cpu",
                torch=str(t.__version__),
                sources={
                    k: digest(HERE / k)
                    for k in (
                        "conditioning.py",
                        "condition_issue.py",
                        "predict.py",
                        "innovations.py",
                        "thinning.py",
                        "likelihood.py",
                        "spectral.py",
                        "dependence.py",
                        "dependence_fit.json",
                        "likelihood_fit.json",
                        "spectral_fit.json",
                        "regional/western_reference_folds.csv",
                    )
                },
            )
            if not args.smoke and receipt.exists():
                old = read(receipt)
                assert all(old[k] == v for k, v in rec.items())
                assert old["file"] == digest(dest)
                continue
            if args.smoke:
                ix = ix[:12]
            tic = time.monotonic()
            bank, info = one(raw, model, seed, name, ix, first, nxt, weights, pars)
            print(name, seed, "time", round(time.monotonic() - tic, 2), flush=True)
            if args.smoke:
                print(info)
                return
            sha = thinning.arrays(dest, ix=ix, first=first, nxt=nxt, forecast=bank)
            dump(receipt, dict(rec, file=sha, diagnostics=info))
            del bank


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seeds", type=int, nargs="+", choices=(17, 42), default=(17, 42)
    )
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args())
