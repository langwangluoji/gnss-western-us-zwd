"""Nested reference subsets. No target observation reader or training."""

import io
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from domain import HERE, STORE, read, digest, immutable, table, dump, inputs
from geostatistics import solve

HOME = STORE / "thinning"
PLAN = HERE / "thinning_plan.json"
TYPES = ("random", "spread")
SIZES = (48, 96)
N = 4
FITS = ("111", "101", "attention", "continued")
SEEDS = (17, 42)
REG = HERE / "thinning_reference.json"


def open_plan():
    if (STORE / "verification").exists() or (HERE / "evaluation_seal.json").exists():
        raise RuntimeError("Already sealed")


def arrays(path, **kwargs):
    b = io.BytesIO()
    np.savez(b, **kwargs)
    immutable(path, b.getvalue())
    return digest(path)


def order(d, p):
    """Largest minimum distance, using the same first code as the permuted design."""
    ids = [p[0]]
    dist = d[p[0]].copy()
    dist[p[0]] = -np.inf
    for _ in range(len(p) - 1):
        i = p[np.argmax(dist[p])]
        ids.append(i)
        dist = np.minimum(dist, d[i])
        dist[i] = -np.inf
    assert len(set(ids)) == len(p)
    return np.array(ids)


def masks(g):
    xy = g[:, :2].astype(float)
    d = cdist(xy, xy)
    rng = np.random.default_rng(25081225)
    assert len(xy) == 182
    for j in range(N):
        p = rng.permutation(len(xy))
        for design, indices in zip(TYPES, (p, order(d, p))):
            for k in SIZES:
                use = np.zeros(len(xy), bool)
                use[indices[:k]] = True
                yield f"{design}_{k}_{j}", use


def sample(data):
    assert len(data["ts"]) == 2676
    positions = 4 * np.arange(669) + np.random.default_rng(25091225).integers(
        0, 4, size=669
    )
    assert len(np.unique(data["ts"][positions] // 24)) == 669
    valid = np.isfinite(data["z"][data["ts"][positions] - data["start"]])
    layouts = dict(masks(data["g"]))
    counts = np.stack([valid[:, u].sum(1) for u in layouts.values()])
    ok = np.all(counts >= 24, 0)
    if not ok.any():
        raise ValueError("No common support")
    return positions[ok], layouts, (counts < 24).sum(1)


def filtered(data, ix, mask):
    z = data["z"].copy()
    z[:, ~mask] = np.nan
    assert np.all(np.isfinite(z[data["ts"][ix] - data["start"]]).sum(-1) >= 24)
    return dict(z=z, ts=data["ts"][ix], start=data["start"], g=data["g"], q=data["q"])


def check():
    record = read(REG)
    assert record["reference"] == digest(STORE / "references.npz") and record[
        "plan"
    ] == digest(PLAN)
    assert record["builder"] == digest(HERE / "thinning.py") and record[
        "kriging"
    ] == digest(HERE / "geostatistics.py")
    for k in ("networks", "support"):
        assert record[k] == digest(HERE / f"thinning_{k}.csv")
    for name, s in record["files"].items():
        assert digest(HOME / name / "geometry.npz") == s
    return record


def generate():
    open_plan()
    data = inputs()
    ix, layouts, fail = sample(data)
    g, q = data["g"].astype(float), data["q"].astype(float)
    files = {}
    network = []
    support = []
    for (name, mask), failed in zip(
        list(layouts.items()) + [("full", np.ones(len(g), bool))], [*fail, 0]
    ):
        state = filtered(data, ix, mask)
        obs = state["z"][state["ts"] - state["start"]].astype(float)
        result, meta = solve(g, q, obs)
        if name == "full":
            from geostatistics import FILE

            with np.load(FILE) as f:
                for tag in ("kriging", "idw"):
                    np.testing.assert_allclose(
                        f[tag][ix], result[tag], rtol=0, atol=1e-8
                    )
        cnt = np.isfinite(obs).sum(1)
        dist = meta["km"]
        dh = np.abs(meta["dh"])
        files[name] = arrays(
            HOME / name / "geometry.npz",
            kept=mask,
            ix=ix,
            km=dist,
            count=cnt,
            idw=result["idw"],
            kriging=result["kriging"],
        )
        network.extend(dict(layout=name, station=st) for st in data["refs"][mask])
        support.append(
            dict(
                layout=name,
                slots=mask.sum(),
                positions=len(np.unique(g[mask, :2], axis=0)),
                lost=failed,
                common=len(ix),
                minimum=cnt.min(),
                median=np.median(cnt),
                maximum=cnt.max(),
                mean=cnt.mean(),
                km50=np.median(dist),
                km90=np.quantile(dist, 0.9),
                over100=(dist > 100).mean(),
                height50=np.median(dh),
                inside=meta["interior"].mean(),
            )
        )
    table(HERE / "thinning_networks.csv", pd.DataFrame(network))
    table(HERE / "thinning_support.csv", pd.DataFrame(support))
    report = dict(
        reference=digest(STORE / "references.npz"),
        plan=digest(PLAN),
        builder=digest(HERE / "thinning.py"),
        kriging=digest(HERE / "geostatistics.py"),
        networks=digest(HERE / "thinning_networks.csv"),
        support=digest(HERE / "thinning_support.csv"),
        common=len(ix),
        files=files,
    )
    dump(REG, report)
    print(pd.DataFrame(support).round(3).to_string(index=False))
    assert check() == report


if __name__ == "__main__":
    generate()
