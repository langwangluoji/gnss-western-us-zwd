"""Issue predictions in mm. Reads training checkpoints and reference bins only."""

import argparse
import time

import numpy as np
import pandas as pd
import torch as t

from domain import GF, US, STORE, WORK, HERE, inputs, digest, dump, read
from inductive import Geographic, net

t.set_num_threads(2)
t.backends.cuda.matmul.allow_tf32 = True
DEV = STORE / "development"
PRED = STORE / "predicted"
OLD = ("cnn", "patch", "stgcn", "wave")
LADDER = ("base", "temporal", "aux", "graph", "joint")
CANDIDATES = (
    net.PANEL
    + net.SECOND
    + ("attention", "full_raw", "full_relative")
    + tuple(
        loc + "_" + mode
        for loc in ("mixed", "south", "north")
        for mode in ("absolute", "relative")
    )
)
MAIN = OLD + LADDER[:-1] + ("continued",) + CANDIDATES
SEEDS = (17, 42)


class Base(net.Evolution):
    def __init__(self):
        super().__init__("blind")

    def forward(self, x, g, q, active, h):
        return super().forward(
            x[..., 1:], g, q, active, h, x.new_full((*q.shape[:2], 168), float("nan"))
        )


def load(tag, seed, device="cuda"):
    if tag == "continued":
        file = GF / f"v56_transport/control_{seed}/final.pt"
        expected = (
            pd.read_csv(US / "20261218_v56_transport/manifest.csv")
            .set_index(["arm", "seed"])
            .loc[("control", seed), "weights"]
        )
        model = net.Model("joint")
    elif tag in LADDER:
        file = GF / (
            f"v40_evolution/blind_{seed}/final.pt"
            if tag == "base"
            else f"v48_joint/{tag}_{seed}/final.pt"
        )
        expected = (
            pd.read_csv(US / "20261217_v48_joint/manifest.csv")
            .set_index(["arm", "seed"])
            .loc[(tag, seed), "weights"]
        )
        model = Base() if tag == "base" else net.Model(tag)
    elif tag in OLD:
        if tag == "cnn":
            file = GF / f"v57_frozen/cnn_{seed}.pt"
            expected = read(US / "20261218_v57_frozen/freeze.json")["hashes"][file.name]
            model = net.CNN()
        else:
            name = f"{tag}/cnn_{seed}.pt"
            file = GF / "v58_transfer" / name
            expected = (
                pd.read_csv(US / "20261218_v58_transfer/weights.csv")
                .set_index("model")
                .loc[name, "sha256"]
            )
            model = net.Patch() if tag == "patch" else net.Graph(tag == "wave")
    else:
        if tag in net.PANEL + net.SECOND:
            folder = WORK / "fit"
            model = net.Experiment(tag)
        elif tag == "attention":
            folder = WORK / "attention"
            model = net.AttentionField()
        else:
            assert tag in CANDIDATES
            folder = WORK / "geography"
            model = Geographic(tag)
        file = folder / f"{tag}_{seed}/final.pt"
        record = file.with_name("receipt.json")
        if not record.exists():
            raise FileNotFoundError("Not trained: " + file.parent.name)
        receipt = read(record)
        assert (
            receipt["steps"] == 26000
            and receipt["seed"] == seed
            and receipt["arm"] == tag
        )
        assert receipt["lock"] == digest(folder / "lock.json")
        expected = receipt["weights"]
    assert digest(file) == expected, file.name
    model.load_state_dict(t.load(file, weights_only=True, map_location="cpu"))
    return model.eval().to(device), expected


def development():
    folder = GF / "data_v1"
    geom = np.load(folder / "geometry.npz")
    c = read(GF / "tongji_v3/formal_01/contract.json")
    start = int(np.load(folder / "hours.npy")[0])
    z = np.load(folder / "train.npy", mmap_mode="r")[:, :, 0]
    ts = np.asarray(c["origins"], dtype="i8")
    assert ts[0] >= 429528 and ts[-1] + 6 < 438288
    for key, ids in c["split"]["layouts"].items():
        if key.endswith("_0.2"):
            assert set(ids) <= set(c["split"]["fit"])
            yield (
                key,
                dict(
                    g=geom["train"][ids],
                    q=geom["dev"],
                    z=z[:, ids].copy(),
                    ts=ts,
                    start=start,
                ),
            )


@t.inference_mode()
def infer(model, tag, data, law=False, bsize=6, device="cuda", hook=None):
    z = t.as_tensor(data["z"], device=device, dtype=t.float32)
    g = t.as_tensor(data["g"], device=device, dtype=t.float32).expand(bsize, -1, -1)
    q = t.as_tensor(data["q"], device=device, dtype=t.float32).expand(bsize, -1, -1)
    active = t.ones(g.shape[:2], device=device, dtype=t.bool)
    start = int(data["start"])
    ts = data["ts"]
    assert ts.min() >= start + 336 and ts.max() < start + len(z)
    padded = np.pad(ts, (0, -len(ts) % bsize), mode="edge")
    batches = t.as_tensor(padded, device=device, dtype=t.int64).reshape(-1, bsize)
    h = batches[0].clone()
    back = t.arange(-336, 1, device=device)

    def forward():
        x = z[h[:, None] - start + back].transpose(1, 2).contiguous()
        if tag in OLD:
            return (model(x[..., -168:], g, q, active) * 45 + 80,)
        p, _, (s, r, f) = model(x, g, q, active, h)
        result = (p * 45 + 80,)
        if law:
            result = result + (s, r, f)
        if hook is not None:
            result = result + hook()
        return result

    if device == "cuda":
        stream = t.cuda.Stream()
        stream.wait_stream(t.cuda.current_stream())
        with t.cuda.stream(stream):
            for _ in range(3):
                forward()
        t.cuda.current_stream().wait_stream(stream)
        graph = t.cuda.CUDAGraph()
        with t.cuda.graph(graph):
            block = forward()
    else:
        block = forward()
    # Bound VRAM even when returning all 16 factors at every horizon.
    result = [np.empty((len(padded), *v.shape[1:]), "f4") for v in block]
    stride = 12
    buf = [t.empty((stride, *v.shape), dtype=v.dtype, device=v.device) for v in block]
    for i, time_batch in enumerate(batches):
        h.copy_(time_batch)
        if device == "cuda":
            graph.replay()
        else:
            block = forward()
        for dst, val in zip(buf, block):
            dst[i % stride].copy_(val)
        if i % stride == stride - 1 or i + 1 == len(batches):
            count = i % stride + 1
            for arr, dst in zip(result, buf):
                arr[(i + 1 - count) * bsize : (i + 1) * bsize] = (
                    dst[:count].flatten(0, 1).cpu().numpy()
                )
    for cached, direct in zip(block, forward()):
        t.testing.assert_close(cached, direct, atol=1e-3, rtol=1e-5)
    assert all(np.isfinite(v).all() for v in result)
    return [v[: len(ts)] for v in result]


def dev_replay(device="cuda"):
    DEV.mkdir(exist_ok=True, parents=True)
    report = []
    for seed in SEEDS:
        model, key = load("continued", seed, device)
        for layout, sample in development():
            dest = DEV / f"{seed}_{layout}.npz"
            if dest.exists():
                with np.load(dest) as f:
                    p, s, r, factor = [f[k] for k in ("p", "s", "r", "f")]
            else:
                p, s, r, factor = infer(model, "continued", sample, True, device=device)
            ref = GF / f"v56_transport/control_{seed}_{layout}.npz"
            values = {}
            with np.load(ref) as old:
                for k, x in dict(
                    p=p, s=s, f=factor[:, :, ::6], memory=r[:, :, 1:].prod(-1)
                ).items():
                    values[k] = float(np.abs(x - old[k]).max())
                    np.testing.assert_allclose(
                        x, old[k], atol=2.0e-3 if k == "p" else 4.0e-4, rtol=1.0e-5
                    )
            if not dest.exists():
                np.savez(dest, p=p, s=s, r=r, f=factor)
            report.append(
                dict(
                    layout=layout,
                    seed=seed,
                    weights=key,
                    original=digest(ref),
                    data=digest(dest),
                    differences=values,
                )
            )
            print("2019", seed, layout, values, flush=True)
        del model
        t.cuda.empty_cache()
    dump(HERE / "development_replay.json", report)


def issue(tag, seed, sample, device="cuda"):
    tic = time.monotonic()
    PRED.mkdir(exist_ok=True, parents=True)
    dest = PRED / f"{tag}_{seed}.npz"
    manifest = dest.with_suffix(".json")
    if manifest.exists():
        r = read(manifest)
        assert r["data"] == digest(dest) and r["code"] == digest(HERE / "predict.py")
        return
    if (STORE / "verification").exists():
        raise ValueError("The site scores have already been released.")
    model, weights = load(tag, seed, device)
    law = tag == "continued"
    names = ["p", "s", "r", "f"] if law else ["p"]
    y = infer(model, tag, sample, law, device=device)
    assert len(y) == len(names) and y[0].shape == (
        len(sample["ts"]),
        len(sample["q"]),
        7,
    )
    temp = dest.with_suffix(".partial.npz")
    np.savez(temp, **dict(zip(names, y)))
    if dest.exists():
        assert digest(dest) == digest(temp)
    temp.replace(dest)
    info = dict(
        model=tag,
        seed=seed,
        weights=weights,
        code=digest(HERE / "predict.py"),
        packed=read(HERE / "reference_snapshot.json")["packed"],
        data=digest(dest),
        parameters=sum(p.numel() for p in model.parameters()),
        device=device,
        core=digest(WORK / "core/wet_field.py"),
        shape=list(y[0].shape),
        law=law,
    )
    dump(manifest, info)
    print(tag, seed, round(time.monotonic() - tic, 1), info["data"][:12], flush=True)
    del model
    t.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["dev", "issue"])
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--models", nargs="+", default=list(MAIN))
    parser.add_argument("--available", action="store_true")
    a = parser.parse_args()
    if a.mode == "dev":
        dev_replay(a.device)
    else:
        dataset = inputs()
        for tag in a.models:
            for seed in SEEDS:
                try:
                    issue(tag, seed, dataset, a.device)
                except FileNotFoundError as ex:
                    if not a.available or not str(ex).startswith("Not trained:"):
                        raise
                    print(str(ex), flush=True)
