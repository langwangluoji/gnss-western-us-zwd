"""Generate matched test panels, including extra partial-identification cases."""

import argparse
import json
from collections import defaultdict

import numpy as np
from scipy.special import expit

from mechanism import features
from world import (
    HERE,
    OUT,
    MEAN,
    VELOCITY,
    GAPS,
    conditional,
    draw,
    evaluation_cases,
    layout,
    lock,
    sha,
    write_json,
)

SPECS = json.loads((HERE / "ambiguity_design.json").read_bytes())
PANELS = ("main", "stress", "width")
CACHE = OUT / "panels"


def cases(name):
    if name in ("main", "stress"):
        yield from evaluation_cases(name == "stress")
    elif name == "width":
        for k in range(400, 416):
            for width in SPECS["widths"]:
                for gap in GAPS:
                    g = layout(k, "open", gap, width=width)
                    yield (
                        (name, k, width, gap),
                        g,
                        draw(g, [90172, k], 128),
                        VELOCITY,
                        12.0,
                    )
    else:
        raise ValueError(name)


def panel(name):
    rows = defaultdict(list)
    keys = []
    coef = [
        x["positive_coefficients"]
        for x in json.loads((HERE / "mechanism/gate.json").read_bytes())
    ]
    for key, g, b, v, tau in cases(name):
        keys.append(key)
        p, a, c, post, linear, fp, fm, fl = conditional(g, b.obs, v, tau)
        f = features(g, b).numpy()
        q = expit(2 * f @ np.array(coef).T)
        for k, val in dict(
            obs=b.obs,
            xy=g.xy,
            query=g.q,
            issue=b.issue,
            truth=b.target - MEAN,
            sign=b.sign,
            p=p,
            post=post,
            linear=linear,
            expert_delta=a - c,
            known_var=(fp.var + fm.var) / 2,
            lin_var=fl.var,
            gate=q,
        ).items():
            rows[k].append(val)
    return keys, {k: np.stack(v) for k, v in rows.items()}


def source():
    return {
        n: sha(HERE / n)
        for n in (
            "world.py",
            "motion.py",
            "mechanism.py",
            "mechanism/gate.json",
            "protocol.json",
            "architecture.json",
            "ambiguity_design.json",
            "panel_motion.py",
        )
    }


def retrieve(name):
    path = CACHE / f"{name}.npz"
    metadata = CACHE / f"{name}.json"
    if metadata.exists():
        info = json.loads(metadata.read_bytes())
        if info["sha256"] != sha(path) or info["sources"] != source():
            raise ValueError(f"Invalid cached panel {name}")
        return info["keys"], dict(np.load(path, allow_pickle=False))
    keys, d = panel(name)
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **d)
    tmp.replace(path)
    write_json(metadata, dict(keys=keys, sources=source(), sha256=sha(path)))
    return keys, d


def check_panel(name, keys, r):
    counts = {"main": (192, 128), "stress": (128, 64), "width": (416, 128)}
    n, b = counts[name]
    assert len(keys) == n and len(set(tuple(k) for k in keys)) == n
    assert r["obs"].shape == (n, b, 16, 13) and r["truth"].shape == (n, b, 8, 7)
    assert np.all(r["sign"].sum(1) == 0)
    np.testing.assert_array_equal(r["issue"][:, ::2], r["issue"][:, 1::2])
    for k, v in r.items():
        if k != "obs":
            assert np.isfinite(v).all()
    for i in range(0, n, 2):
        assert keys[i][:-1] == keys[i + 1][:-1]
        x, y = r["obs"][i : i + 2]
        for dim in (1, 2):
            np.testing.assert_array_equal(
                np.isfinite(x).sum(dim), np.isfinite(y).sum(dim)
            )
        ok = np.isfinite(x) & np.isfinite(y)
        np.testing.assert_array_equal(x[ok], y[ok])
        np.testing.assert_array_equal(r["truth"][i], r["truth"][i + 1])
    assert (r["lin_var"] + 1.0e-8 >= r["known_var"]).all()
    return dict(
        panel=name,
        conditions=n,
        draws_per_condition=b,
        templates=len(set(k[1] for k in keys)),
        hash=sha(CACHE / f"{name}.npz"),
    )


def main():
    import torch

    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predict", action="store_true")
    args = parser.parse_args()
    for name in PANELS:
        keys, r = retrieve(name)
        meta = check_panel(name, keys, r)
        print(meta, flush=True)
        lock(CACHE / f"check_{name}.json", meta)
        if args.predict:
            from predict_motion import predict

            predict(name, r)


if __name__ == "__main__":
    main()
