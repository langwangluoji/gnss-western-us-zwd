"""Train the attention comparator on the identical sampler, step and loss schedule."""

import sys
import time
from pathlib import Path

from experiment import OUT, SEEDS, N, j, t, tr, np, sha, write, provenance, Experiment
from attention_model import AttentionField


def check():
    inputs, y = j.obs.batch(*(x[0] for x in tr.schedule(17, 4)))
    t.manual_seed(17)
    net = AttentionField().cuda()
    p, level, par = net(*inputs)
    objective = (
        sum(
            tr.objective(
                p[i : i + 1],
                level[i : i + 1],
                y[i : i + 1],
                inputs[2][i : i + 1],
                "attention",
            )
            for i in range(2)
        )
        * 0.5
    )
    risk = objective + 0.035 * tr.composite(p, par, y, inputs[2]) + 0.35 * net.penalty
    risk.backward()
    for k, z in net.named_parameters():
        assert z.grad is not None and t.isfinite(z.grad).all(), k
    assert t.isfinite(p).all() and p.shape == y.shape
    with t.no_grad():
        alt = net(*inputs[:-1], t.randn_like(inputs[-1]))[0]
        t.testing.assert_close(p, alt)
        x, g, q, m, h, _ = inputs
        contaminated = net(x.masked_fill(~m[..., None], 777.0), g, q, m, h)[0]
        t.testing.assert_close(contaminated, p)
        order = t.randperm(q.size(1))
        t.testing.assert_close(
            net(x, g, q[:, order], m, h)[0], p[:, order], atol=0.00005, rtol=0.00005
        )
    cnt = lambda model: sum(v.numel() for v in model.parameters())  # noqa: E731
    print("tested", float(risk.detach()), cnt(net), cnt(Experiment("111")), flush=True)


def train():
    check()
    path = OUT / "attention"
    path.mkdir(exist_ok=True)
    files = provenance()
    for f in (Path(__file__), Path(__file__).with_name("attention_model.py")):
        files[f.resolve().relative_to(Path.cwd()).as_posix()] = sha(f)
    key = path / "lock.json"
    if key.exists():
        import json

        assert json.loads(key.read_bytes())["inputs"] == files
    else:
        write(key, dict(inputs=files, seeds=SEEDS, steps=N, torch=str(t.__version__)))
    tr.Memory = AttentionField
    tr.out = path
    for seed in SEEDS:
        folder = path / f"attention_{seed}"
        if (folder / "receipt.json").exists():
            continue
        start = time.monotonic()
        if not (folder / "done").exists():
            tr.train(seed, "attention", tr.schedule(seed, N))
        error = np.load(folder / "errors.npz")["errors"]
        assert np.isfinite(error).any()
        write(
            folder / "receipt.json",
            dict(
                arm="attention",
                seed=seed,
                steps=N,
                seconds=time.monotonic() - start,
                lock=sha(key),
                weights=sha(folder / "final.pt"),
                dev=sha(folder / "errors.npz"),
                curve=sha(folder / "log.jsonl"),
            ),
        )
        t.cuda.empty_cache()


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        check()
    elif sys.argv[1:] == ["train"]:
        train()
    else:
        raise SystemExit("Choose check or train.")
