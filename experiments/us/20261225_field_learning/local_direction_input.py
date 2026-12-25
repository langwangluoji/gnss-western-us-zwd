"""Obtain 2019 C and D directions using each archived continued member on CPU.

Only 2019 original training-pool reference histories and development geometry
enter the network. No observations at the development queries are read here.
"""

import argparse
import io
from time import monotonic
import numpy as np
from domain import HERE, STORE, WORK, GF, digest, read, dump, immutable
from catalog import SEEDS

PLAN = HERE / "local_direction_plan.json"
DEV = STORE / "local_direction/development"
REPLAY = HERE / "local_direction_inputs.json"


def packet(seed, layout):
    return DEV / f"{seed}_{layout}.npz"


def source():
    parts = [
        PLAN,
        HERE / "local_direction_input.py",
        HERE / "velocity_age_issue.py",
        HERE / "velocity_age.py",
        HERE / "development_replay.json",
        HERE / "predict.py",
        WORK / "core/wet_field.py",
        GF / "tongji_v3/formal_01/contract.json",
        *[GF / "data_v1" / v for v in ("geometry.npz", "train.npy", "hours.npy")],
    ]
    return {x.name: digest(x) for x in parts}


def verify():
    rec = read(REPLAY)
    assert rec["inputs"] == source()
    original = read(HERE / "development_replay.json")
    cfg = read(GF / "tongji_v3/formal_01/contract.json")
    assert len(original) == len(rec["rows"]) == 6
    for row, base in zip(rec["rows"], original):
        seed, key = row["seed"], row["layout"]
        assert seed == base["seed"] and key == base["layout"]
        assert seed in SEEDS and row["weights"] == base["weights"]
        assert row["weights"] == digest(GF / f"v56_transport/control_{seed}/final.pt")
        path = packet(seed, key)
        assert row["file"] == digest(path)
        assert digest(STORE / "development" / path.name) == base["data"]
        with np.load(path) as f:
            np.testing.assert_array_equal(f["ts"], cfg["origins"])
            assert f["q"].shape == (223, 8)
            for k in ("C", "D"):
                x = f[k]
                assert x.shape == (180, 223, 2) and np.isfinite(x).all()
                assert np.linalg.norm(x, axis=-1).max() <= 65.0001
        assert row["error"] < 0.2 and row["median"] < 0.01
    return digest(REPLAY)


def issue(test):
    import torch as t
    from predict import load, development, infer
    from velocity_age_issue import cut, physical_torch, forward

    t.set_num_threads(2)
    out = {"inputs": source(), "rows": []}
    for seed in SEEDS:
        model, weights = load("continued", seed, "cpu")
        assert model.mode == "blind" and model.flow
        for key, d in development():
            start = monotonic()
            path = packet(seed, key)
            if test:
                d = dict(d, ts=d["ts"][:8])

            def run(which):
                def short(x, g, q, active, h):
                    u, j = cut(x, h, which)
                    return model(u, g, q, active, j)

                return infer(
                    short,
                    "continued",
                    d,
                    bsize=8,
                    device="cpu",
                    hook=lambda: (physical_torch(model.flow_raw),),
                )[1]

            values = {k: run(k) for k in ("C", "D")}
            actual = infer(model, "continued", d, bsize=8, device="cpu")[0]
            with np.load(STORE / "development" / path.name) as original:
                delta = abs(actual - original["p"][: len(actual)])
            # Execute the same C and D intervention code as for the new sites.
            with t.inference_mode():
                h = t.as_tensor(d["ts"][:8])
                z = t.as_tensor(d["z"], dtype=t.float32)
                x = (
                    z[h[:, None] - d["start"] + t.arange(-336, 1)]
                    .transpose(1, 2)
                    .contiguous()
                )
                g = t.as_tensor(d["g"], dtype=t.float32).expand(8, -1, -1)
                q = t.as_tensor(d["q"], dtype=t.float32).expand(8, -1, -1)
                result, _ = forward(
                    model, x, g, q, t.ones(g.shape[:2], dtype=t.bool), h, True
                )
                for k, v in values.items():
                    np.testing.assert_array_equal(v[:8], result[k][:, :, 1].numpy())
                np.testing.assert_array_equal(actual[:8], result["F"].numpy())
            print(
                seed,
                key,
                float(delta.max()),
                float(np.median(delta)),
                round(monotonic() - start, 2),
                flush=True,
            )
            assert delta.max() < 0.2 and np.median(delta) < 0.01
            if test:
                break
            buf = io.BytesIO()
            np.savez(buf, ts=d["ts"], q=d["q"], **values)
            immutable(path, buf.getvalue())
            out["rows"].append(
                dict(
                    seed=seed,
                    layout=key,
                    weights=weights,
                    file=digest(path),
                    error=float(delta.max()),
                    median=float(np.median(delta)),
                )
            )
    if not test:
        dump(REPLAY, out)
        print(verify())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    assert (
        not (HERE / "evaluation_seal.json").exists()
        and not (STORE / "verification").exists()
    )
    issue(p.parse_args().test)
