"""Replicate the selected model on pre-2022 NGL reference histories only."""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from compare import windows
from daily import HERE, OUT, dump, sha, stations, timeidx
from filters import components, direct, mapping, vector
from forecast import FAST, reference_data, setup
from neural import H, NCOL, Response, criterion, features, forward
from products import FIRST, properties
from separation import compose, contenders, design, fast_linear, slow_response
from spec import SEEDS, cases
from state import calendar, source

PATH = OUT / "replica"
FIT = list(range(2012, 2022))


def folds(r):
    groups = np.sort(r.physical_group.unique())
    split = np.random.default_rng(20261224).permutation(groups)
    return [r.physical_group.isin(s).values for s in np.array_split(split, 4)]


def training():
    r, z, h = source("ngl", FIRST, 2022)
    end = timeidx("2022-01-01")
    z, h = z[:end], h[:end]
    assert set(r.station) == set(properties("references").station)
    assert set(r.physical_group).isdisjoint(stations("test").physical_group)
    assignment = folds(r)
    assert (np.stack(assignment).sum(0) == 1).all()
    stat = {}
    rows = []
    path = PATH / "examples.bin"
    n = 0
    with path.with_suffix(".part").open("wb") as samples:
        for yr in FIT:
            o = calendar(yr)
            assert o[-1] + 90 < end
            for i, mask in enumerate(assignment):
                q = r[mask].reset_index(drop=True)
                ref = r[~mask].reset_index(drop=True)
                f = setup(z[:, ~mask], h[:, ~mask], ref, q, o)
                labels = z[o[0] : o[-1] + 91, mask]
                y = windows(labels)
                valid = np.isfinite(y).all(-1)
                rows.append(
                    dict(
                        year=yr,
                        fold=i,
                        pseudoqueries=len(q),
                        active=len(f["refs"]),
                        samples=valid.sum(),
                    )
                )
                if not valid.any():
                    continue
                assert "labels" not in f
                x = features(f)[valid]
                y = (y[valid] - windows(f["mu"])[valid]) / windows(f["scale"])[valid]
                assert np.isfinite(x).all() and np.isfinite(y).all()
                np.concatenate([x, y], -1).astype("f4").tofile(samples)
                parts = components(f, valid)
                X = vector(parts).astype("f8")
                Y = y.astype("f8")
                np.testing.assert_array_equal(X[:, :196], x[:, :196])
                a, b, m = design({**f, "labels": labels})
                assert m == len(X)
                if not n:
                    stat.update(mapping(parts))
                    stat.update(A=X.T @ X, B=X.T @ Y, sa=a, sb=b)
                else:
                    stat["A"] += X.T @ X
                    stat["B"] += X.T @ Y
                    stat["sa"] += a
                    stat["sb"] += b
                n += m
            print("reference fit", yr, n, flush=True)
    os.replace(path.with_suffix(".part"), path)
    assert n > 1000 and path.stat().st_size == n * (NCOL + 90) * 4
    for k in ("A", "B", "sa", "sb"):
        stat[k] /= n
    stat["n"] = n
    np.savez(PATH / "stats.npz", **stat)
    pd.DataFrame(rows).to_csv(HERE / "replica_folds.csv", index=False)
    dump(
        dict(
            folds=[r.station[v].tolist() for v in assignment],
            samples=n,
            examples=sha(path),
            stats=sha(PATH / "stats.npz"),
        ),
        HERE / "replica_input.json",
    )


def load():
    meta = json.loads((HERE / "replica_input.json").read_bytes())
    assert meta["stats"] == sha(PATH / "stats.npz")
    with np.load(PATH / "stats.npz") as f:
        return dict(f)


def train(device):
    st = load()
    n = int(st["n"])
    cache = PATH / "examples.bin"
    assert (
        sha(cache) == json.loads((HERE / "replica_input.json").read_bytes())["examples"]
    )
    data = np.memmap(cache, dtype="f4", mode="r", shape=(n, NCOL + 90))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    for seed in SEEDS if n >= 50000 else ():
        dst = PATH / f"replica_{seed}.pt"
        if dst.exists():
            assert (
                sha(dst) == json.loads(dst.with_suffix(".json").read_bytes())["sha256"]
            )
            continue
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        rng = np.random.default_rng(seed)
        net = Response(FAST, st, 48).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0016, weight_decay=0.04)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=10000, eta_min=0.00006
        )
        log = []
        t0 = time.monotonic()
        for i in range(1, 10001):
            batch = torch.from_numpy(data[rng.integers(n, size=768)]).to(device)
            opt.zero_grad(set_to_none=True)
            loss = criterion(net(batch[:, :NCOL]), batch[:, NCOL:], FAST)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()
            if i in (1, 1250, 2500, 5000, 10000):
                assert torch.isfinite(loss)
                log.append([i, float(loss.detach()), round(time.monotonic() - t0, 2)])
        net.cpu().eval()
        tmp = dst.with_suffix(".part")
        torch.save(net.state_dict(), tmp)
        audit = dict(
            device=device, seed=seed, steps=10000, n=n, sha256=sha(tmp), training=log
        )
        dump(audit, dst.with_suffix(".json"))
        os.replace(tmp, dst)
        print("seed", seed, log[-1], flush=True)


def predict():
    st = load()
    b = contenders((st["sa"], st["sb"], int(st["n"])))["month"]
    netlist = []
    proofs = []
    for seed in SEEDS if st["n"] >= 50000 else ():
        path = PATH / f"replica_{seed}.pt"
        d = json.loads(path.with_suffix(".json").read_bytes())
        assert d["sha256"] == sha(path)
        net = Response(FAST, st, 48)
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        netlist.append(net.eval())
        proofs.append(d)
    rows = []
    for case in cases(("original", "additional")):
        z, h, r, q, o = reference_data(case)
        f = setup(z, h, r, q, o)
        p = fast_linear(f, direct(st, end=1))
        slow = slow_response(f, b)
        direct_all = windows(f["mu"]) + windows(f["scale"]) * fast_linear(f, direct(st))
        output = {
            "ngl_ridge": np.maximum(0, direct_all),
            "ngl_linear": compose(f, p, slow),
        }
        if netlist:
            p[..., :H] = np.mean([forward(f, net) for net in netlist], axis=0)
            output["ngl_split"] = compose(f, p, slow)
        np.testing.assert_array_equal(case.read("season"), windows(f["season"]))
        for name, v in output.items():
            d = PATH / case.path.name
            d.mkdir(exist_ok=True)
            dest = d / (name + ".npy")
            assert np.isfinite(v).all()
            np.save(dest, np.ascontiguousarray(v, dtype="f4"))
            rows.append(dict(case=d.name, name=name, sha256=sha(dest)))
        print(case.path.name, len(output), flush=True)
    dump(
        dict(weights=proofs, files=rows, slow=b[[4, 5], 0].tolist()),
        HERE / "replica_archive.json",
    )


if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    pa.add_argument("--device", default="cuda")
    pa.add_argument("actions", nargs="+", choices=["build", "train", "predict"])
    args = pa.parse_args()
    PATH.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(3)
    for act in args.actions:
        if act == "build":
            training()
        elif act == "train":
            train(args.device)
        else:
            predict()
