"""P5 local controlled training. Use 'check' first, then 'run'."""

from graph import GraphMemory, loss, preprocess, transport
import torch as t
from pathlib import Path
import numpy as np
import time, sys, hashlib, json

out = Path(__file__).resolve().parent
root = Path("artifacts/ground_field_v2")
cache = root / "p5_graph"
run = root / "tongji_v3/formal_01"
arms = ["local", "lstm_late", "lstm", "gru_late", "gru", "smooth", "adv", "reverse"]
steps = 1200
batch = 6
t.set_num_threads(2)
t.backends.cuda.matmul.allow_tf32 = False
t.backends.cudnn.allow_tf32 = False


def load(seed, i):
    f = np.load(cache / f"{seed}_{i}.npz")
    assert (
        str(f["sha"])
        == hashlib.sha256(
            (run / f"checkpoints/joint_off_mean_{seed}/best.pt").read_bytes()
        ).hexdigest()
    )
    assert f["origins"].max() + 6 < np.datetime64(
        "2019-01-01" if i < 6 else "2020-01-01", "h"
    ).astype(int)
    x, g, q, p, y = [
        t.tensor(f[k], device="cuda", dtype=t.float32)
        for k in ("x", "g", "q", "p", "y")
    ]
    return (*preprocess(x, g, q), p, y)


def dataset(seed):
    data = [load(seed, i) for i in range(6)]
    return [t.stack(v) for v in zip(*data)]


def take(data, index):
    a, b = index.unbind(-1)
    return [v[a, b] if k in (0, 5, 6, 7) else v[a] for k, v in enumerate(data)]


def forward(model, v, intervene=None):
    x, si, se, qi, qe, adv, p, y = v
    return model(x, si, se, qi, qe, p, intervene)


def train(seed, mode, data, n):
    t.manual_seed(seed)
    model = GraphMemory(mode).cuda()
    opt = t.optim.AdamW(model.parameters(), lr=0.002, fused=True)
    rng = np.random.default_rng(seed)
    idx = t.tensor(rng.integers([6, 360], size=(n, batch, 2)), device="cuda")
    current = idx[0].clone()

    def fb():
        opt.zero_grad(set_to_none=True)
        v = take(data, current)
        y = forward(model, v)
        val = loss(y, v[-1], v[5], mode)
        val.backward()
        t.nn.utils.clip_grad_norm_(model.parameters(), 5)
        return val

    stream = t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        for _ in range(3):
            fb()
    t.cuda.current_stream().wait_stream(stream)
    graph = t.cuda.CUDAGraph()
    with t.cuda.graph(graph):
        val = fb()
    start = time.monotonic()
    trace = t.zeros(n, device="cuda")
    for i in range(n):
        current.copy_(idx[i])
        graph.replay()
        opt.step()
        trace[i] = val.detach()
        if (i + 1) % 300 == 0:
            print(
                seed,
                mode,
                i + 1,
                round(float(trace[i - 299 : i + 1].mean()), 4),
                flush=True,
            )
    assert t.isfinite(trace).all() and all(
        t.isfinite(p).all() for p in model.parameters()
    )
    print(
        "train",
        seed,
        mode,
        n,
        round(time.monotonic() - start, 2),
        "s",
        t.cuda.max_memory_allocated() // 2**20,
        "MiB",
        flush=True,
    )
    return model, trace.cpu().numpy()


def check():
    a = t.arange(12) * np.pi / 6
    edge = t.stack([a.cos(), a.sin(), a * 0, t.ones_like(a) * 0.5], -1)
    for speed in (-10, 0, 10):
        z = 80 + 0.1 * (edge[:, 0:1] * 50 - speed * t.arange(8))
        rate, ok = transport(z, edge)
        assert ok and abs(rate + speed * 0.1) < 0.2, (speed, rate)
    data = dataset(17)
    v = take(data, t.tensor([[0, 0], [1, 1]], device="cuda"))
    m = GraphMemory("lstm").cuda()
    assert t.equal(forward(m, v), v[-2])
    x, si, se = v[:3]
    old = m.messages(x, si, se)
    b = x.clone()
    b[:, :, 4:] += 10
    t.testing.assert_close(m.messages(b, si, se)[:, :, :4], old[:, :, :4])
    assert m.messages(t.zeros_like(x), si, se).abs().max() == 0
    for arm in ["adv", "gru_late"]:
        model, _ = train(17, arm, data, 40)
        z = forward(model, v)
        assert (z - v[-2]).abs().mean() > 0
        v[-1] = t.full_like(v[-1], float("nan"))
        t.testing.assert_close(z, forward(model, v))
    print("checks passed", flush=True)


@t.no_grad()
def evaluate(seed, models):
    results = {}
    for i in range(6, 15):
        data = load(seed, i)

        def chunk(start):
            return [
                (
                    v[start : start + 12]
                    if k in (0, 5, 6, 7)
                    else v[None].expand(12, *v.shape)
                )
                for k, v in enumerate(data)
            ]

        ref = data[-2] - data[-1]
        results.setdefault("joint", []).append(ref.cpu().numpy())
        for name, m in models.items():
            for action in (
                [None, "reverse", "no_direction"] if name == "lstm" else [None]
            ):
                label = name if not action else "lstm_" + action
                pred = t.cat([forward(m, chunk(j), action) for j in range(0, 180, 12)])
                assert pred.isfinite().all()
                results.setdefault(label, []).append((pred - data[-1]).cpu().numpy())
        print("eval", seed, i, flush=True)
    np.savez(cache / f"errors_{seed}.npz", **results)


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        check()
    elif sys.argv[1:] == ["run"]:
        digest = hashlib.sha256(
            b"".join(
                (out / p).read_bytes() for p in ["graph.py", "train.py", "cache.py"]
            )
        ).hexdigest()
        for seed in [17, 42]:
            data = dataset(seed)
            models = {}
            for arm in arms:
                path = cache / f"{arm}_{seed}.pt"
                if path.exists():
                    state = t.load(path, weights_only=True)
                    assert state["digest"] == digest
                    model = GraphMemory(arm).cuda()
                    model.load_state_dict(state["model"])
                else:
                    model, trace = train(seed, arm, data, steps)
                    t.save(
                        dict(
                            digest=digest,
                            model=model.state_dict(),
                            loss=t.tensor(trace),
                        ),
                        path.with_suffix(".tmp"),
                    )
                    path.with_suffix(".tmp").replace(path)
                models[arm] = model.eval()
            del data
            evaluate(seed, models)
    else:
        raise SystemExit("check or run")
