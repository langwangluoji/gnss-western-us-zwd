"""Matched changes to the archived reference-only graph. Import from repository root."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261217_v48_joint"))
import joint as j  # noqa: E402
from run import geom, groups, hours, orig, sp  # noqa: E402

np, t, tr = j.np, j.t, j.tr
OUT = j.root / "field_learning"
OUT.mkdir(exist_ok=True)
PANEL = ("111", "110", "101", "011", "100", "010", "001", "000")
SECOND = ("still", "terrain", "short", "delta", "inject", "marginal")
N = 26000
SEEDS = [17, 42]


def sha(path):
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def write(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    tmp.replace(path)


def mute(layer, args, result):
    return result * 0


def constant_height(layer, args, result):
    # 1 + 3 * sigmoid(log(2/3)) = 2.2 km
    return result * 0 + math.log(2.0 / 3.0)


def reset_delta(layer, args):
    x = args[0]
    return (t.cat([x[..., :1] * 0, x[..., 1:]], -1),)


class Experiment(j.Model):
    def __init__(self, variant):
        super().__init__("joint")
        if variant not in (*PANEL, *SECOND):
            raise ValueError(variant)
        self.variant_id = variant
        graph, routing, height = variant if variant in PANEL else "111"
        if graph == "0":
            self.value.register_forward_hook(mute)
        if routing == "0":
            self.route.register_forward_hook(mute)
        if height == "0":
            self.height.register_forward_hook(constant_height)
        if variant == "still":
            self.flow = False
        if variant == "short":
            self.long.register_forward_hook(mute)
        if variant == "delta":
            self.update.register_forward_pre_hook(reset_delta)
        if variant == "inject":
            self.inject.register_forward_hook(mute)

    def forward(self, x, g, q, active, issue, own=None, intervention=""):
        if self.variant_id == "terrain":

            def xyz(a):
                return t.cat([a[..., :3], a[..., 3:] * 0], -1)

            g, q = xyz(g), xyz(q)
        return super().forward(x, g, q, active, issue, None, intervention)


def marginal(p, params, y, q):
    s = params[0]
    z = (p - y.nan_to_num()) * 45 / s
    m = y.isfinite()
    return ((s.log() + 0.5 * z.square()) * m).sum() / m.sum().clamp_min(1)


def provenance():
    import run
    import inspect

    files = [Path(__file__), HERE / "design.json", run.base / "contract.json"]
    for name in ("train.npy", "dev.npy", "geometry.npz", "hours.npy", "split.csv"):
        files.append(run.data / name)
    for seed in SEEDS:
        files.append(j.root / f"refinement_v4_backbone/samples_{seed}.npz")
    files += [
        Path(inspect.getfile(sys.modules[k]))
        for k in (
            "joint",
            "model",
            "train",
            "evolution",
            "observations",
            "dual",
            "encoders",
            "history",
            "scale",
            "evaluation",
            "run",
            "density",
            "transport",
            "dynamics",
            "score",
        )
    ]
    return {p.resolve().relative_to(Path.cwd()).as_posix(): sha(p) for p in files}


def check():
    assert set(groups[sp["fit"]]).isdisjoint(
        {__import__("run").site[s] for s in geom["dev_ids"]}
    )
    assert min(orig) >= 429528 and max(orig) + 6 <= hours[-1] < 438288
    args, y = j.obs.batch(*(a[0] for a in tr.schedule(17, 4)))
    assert not args[-1].isfinite().any()
    t.manual_seed(17)
    current = j.Model("joint").cuda()
    with t.no_grad():
        ref = current(*args)[0]
    diffs = {}
    for v in [*PANEL, *SECOND]:
        t.manual_seed(17)
        net = Experiment(v).cuda()
        for k, a in net.state_dict().items():
            t.testing.assert_close(a, current.state_dict()[k], rtol=0, atol=0)
        p, _, par = net(*args)
        loss = (
            (p - y.nan_to_num()).square().mean()
            + 0.035
            * (marginal if v == "marginal" else tr.composite)(p, par, y, args[2])
            + 0.35 * net.penalty
        )
        loss.backward()
        assert all(
            t.isfinite(z.grad).all() for z in net.parameters() if z.grad is not None
        )
        changed = float((ref - p).abs().max().detach() * 45)
        assert (changed == 0) == (v in ("111", "marginal")), (v, changed)
        with t.no_grad():
            t.testing.assert_close(net(*args[:-1], t.randn_like(args[-1]))[0], p)
            contaminated = args[0].masked_fill(~args[3][..., None], 800.0)
            t.testing.assert_close(net(contaminated, *args[1:])[0], p)
            if v == "delta":
                assert net.update[-1].weight.grad is not None
        diffs[v] = changed
    print("Forward/gradient checks", diffs, flush=True)
    return diffs


def training(arms, seeds, label="fit"):
    source = provenance()
    target = OUT / label
    target.mkdir(exist_ok=True)
    if (target / "lock.json").exists():
        assert json.loads((target / "lock.json").read_bytes())["inputs"] == source
    else:
        write(
            target / "lock.json",
            dict(
                inputs=source,
                torch=str(t.__version__),
                device=t.cuda.get_device_name(),
                steps=N,
                seeds=SEEDS,
                checks=check(),
            ),
        )
    tr.Memory = Experiment
    tr.out = target
    normal = tr.composite
    plans = {s: tr.schedule(s, N) for s in seeds}
    for arm in arms:
        tr.composite = marginal if arm == "marginal" else normal
        for seed in seeds:
            path = target / f"{arm}_{seed}"
            if (path / "receipt.json").exists():
                assert json.loads((path / "receipt.json").read_bytes())[
                    "weights"
                ] == sha(path / "final.pt")
                continue
            tic = time.monotonic()
            if not (path / "done").exists():
                tr.train(seed, arm, plans[seed])
            logits = [
                json.loads(line)
                for line in (path / "log.jsonl").read_text().splitlines()
            ]
            assert logits[-1]["step"] == N
            receipt = dict(
                arm=arm,
                seed=seed,
                seconds=time.monotonic() - tic,
                steps=N,
                lock=sha(target / "lock.json"),
                weights=sha(path / "final.pt"),
                dev=sha(path / "errors.npz"),
                curve=sha(path / "log.jsonl"),
            )
            if arm == "111":
                archive = j.out / f"joint_{seed}"
                x, y = [
                    np.load(sub / "errors.npz")["errors"] for sub in (path, archive)
                ]
                receipt["replay_max_mm"] = float(np.nanmax(abs(x - y)))
                receipt["archive_weights"] = sha(archive / "final.pt")
            write(path / "receipt.json", receipt)
            print(receipt, flush=True)
            t.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check", "panel", "secondary", "both"])
    parser.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=SEEDS)
    a = parser.parse_args()
    if a.mode == "check":
        print(provenance())
        check()
    else:
        training(
            dict(panel=PANEL, secondary=SECOND, both=PANEL + SECOND)[a.mode], a.seeds
        )
