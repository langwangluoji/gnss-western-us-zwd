"""Compute every nonstationary innovation share before any target series is read."""

import io
import numpy as np
import pandas as pd
from domain import HERE, STORE, read, dump, digest, immutable, table, inputs
from catalog import SEEDS, PRED
from innovations import trajectory
from assess_law import permutation
from coherence import FEATURES, FIT, CEILING, anchor, design, share, support

FILES = STORE / "coherence"
INDEX = HERE / "coherence_issued.json"
NAMES = tuple(FEATURES) + ("shuffled",)


def parameters():
    fit = read(FIT)
    for name, sha in fit["inputs"].items():
        assert digest(HERE / name) == sha
    w, b = anchor()
    np.testing.assert_array_equal(fit["shares"], b)
    assert set(fit["models"]) == set(FEATURES)
    return w, b, {k: np.asarray(v) for k, v in fit["models"].items()}


def calculate(feature, sd, b, models, shuffled):
    x = design(feature, sd)
    out = {name: share(b, x, models[name]) for name in FEATURES}
    lo = x.copy()
    lo[..., 3] = x[shuffled, ..., 3]
    out["shuffled"] = share(b, lo, models["combined"])
    for p in out.values():
        assert p.shape == sd.shape and p.min() >= 0 and p.max() <= CEILING
    return out


def evidence(inventory=False):
    if inventory and not INDEX.exists():
        return dict(pending=[INDEX.name])
    _, b, models = parameters()
    index = read(INDEX)
    assert digest(FIT) == index["fit"] and digest(__file__) == index["issuance"]
    assert (
        digest(STORE / "references.npz") == index["sample"]
        and digest(HERE / "coherence_shares.csv") == index["table"]
    )
    assert set(index["seeds"]) == set(map(str, SEEDS))
    for seed in SEEDS:
        item = index["seeds"][str(seed)]
        assert digest(PRED / f"continued_{seed}.npz") == item["forecast"]
        p = FILES / f"shares_{seed}.npz"
        assert digest(p) == item["shares"]
        with np.load(p) as f:
            for name in NAMES:
                val = f[name]
                assert (
                    val.shape == (2676, 150, 7)
                    and val.min() >= 0
                    and val.max() <= CEILING
                )
    return dict(fit=digest(FIT), index=digest(INDEX))


def issue():
    if (STORE / "verification").exists():
        raise RuntimeError("Do not update after release")
    sample = inputs()
    _, b, models = parameters()
    ts = sample["ts"]
    perm = permutation(ts)
    observed = np.isfinite(sample["z"][ts - int(sample["start"])])
    key = support(sample["g"], sample["q"], observed)
    cal = np.asarray(read(HERE / "dependence_fit.json")["scale"])
    results = []
    cases = {}
    for seed in SEEDS:
        f = PRED / f"continued_{seed}.npz"
        assert digest(f) == read(f.with_suffix(".json"))["data"]
        with np.load(f) as pkt:
            fct, r, s = (pkt[k].astype(float) for k in ("f", "r", "s"))
            L = np.linalg.cholesky(trajectory(fct, r))
            sd = s * cal * np.diagonal(L, axis1=-2, axis2=-1)
        gates = calculate(key, sd, b, models, perm)
        dest = FILES / f"shares_{seed}.npz"
        buf = io.BytesIO()
        np.savez(buf, ts=ts, names=sample["names"], perm=perm, **gates)
        immutable(dest, buf.getvalue())
        cases[seed] = dict(forecast=digest(f), shares=digest(dest))
        for tag, v in gates.items():
            for k in range(7):
                a = v[..., k]
                quantile = np.quantile(a, [0.05, 0.50, 0.95])
                results.append(
                    dict(
                        seed=seed,
                        model=tag,
                        lead=k,
                        base=b[k],
                        mean=a.mean(),
                        sd=a.std(),
                        q05=quantile[0],
                        q50=quantile[1],
                        q95=quantile[2],
                        avg_within_sd=a.std(0).mean(),
                        between_sd=a.mean(0).std(),
                    )
                )
    df = pd.DataFrame(results)
    table(HERE / "coherence_shares.csv", df)
    dump(
        INDEX,
        dict(
            fit=digest(FIT),
            issuance=digest(__file__),
            sample=digest(STORE / "references.npz"),
            table=digest(HERE / "coherence_shares.csv"),
            seeds=cases,
        ),
    )
    print("Committed inputs", evidence(), flush=True)
    print(
        df[(df.seed == 17) & (df.model == "combined")].round(4).to_string(index=False)
    )


if __name__ == "__main__":
    issue()
