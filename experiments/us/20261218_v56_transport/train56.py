"""Paired end-to-end continuation; never select a checkpoint from development."""

from flow56 import *


def run(arm, seed, seq):
    folder = out / f"{arm}_{seed}"
    folder.mkdir(exist_ok=True)
    digest = hashlib.sha256(
        (here / "flow56.py").read_bytes() + Path(__file__).read_bytes()
    ).hexdigest()
    if (folder / "done").exists():
        assert (folder / "done").read_text() == digest
        return
    t.manual_seed(seed)
    net = Model(arm, seed).cuda().train()
    backbone = [p for k, p in net.named_parameters() if not k.startswith("exchange.")]
    params = [dict(params=backbone)]
    if arm != "control":
        params.append(dict(params=list(net.exchange.parameters())))
    opt = t.optim.AdamW(params, fused=True)
    start = 0
    if (folder / "last.pt").exists():
        ck = t.load(folder / "last.pt", map_location="cpu", weights_only=True)
        assert ck["sig"] == digest
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        start = ck["step"]
    cur = [x[0].clone() for x in seq]

    def fb():
        opt.zero_grad(set_to_none=True)
        args, y = obs.batch(*cur)
        p, r, par = net(*args)
        loss = (
            sum(
                tr.objective(
                    p[i : i + 1],
                    r[i : i + 1],
                    y[i : i + 1],
                    args[2][i : i + 1],
                    "joint",
                )
                for i in range(2)
            )
            * 0.5
        )
        loss = loss + 0.035 * tr.composite(p, par, y, args[2]) + 0.35 * net.penalty
        loss.backward()
        return loss.detach(), t.nn.utils.clip_grad_norm_(net.parameters(), 3)

    stream = t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        for _ in range(4):
            fb()
    t.cuda.current_stream().wait_stream(stream)
    graph = t.cuda.CUDAGraph()
    with t.cuda.graph(graph):
        loss, norm = fb()
    tick = time.monotonic()
    trainlog = []
    for i in range(start, steps):
        for dst, src in zip(cur, seq):
            dst.copy_(src[i])
        scale = min((i + 1) / 150, 1) * (
            0.1 + 0.45 * (1 + math.cos(math.pi * i / steps))
        )
        for group, lr in zip(opt.param_groups, [0.00003, 0.0005]):
            group["lr"] = scale * lr
        graph.replay()
        opt.step()
        if (i + 1) % 50 == 0:
            assert np.isfinite(float(loss) + float(norm))
            trainlog.append([float(loss), float(norm)])
        if (i + 1) % 500 == 0:
            dt = time.monotonic() - tick
            row = [arm, seed, i + 1, *np.mean(trainlog, 0).tolist(), dt]
            print(row, flush=True)
            t.save(
                {
                    "sig": digest,
                    "net": net.state_dict(),
                    "opt": opt.state_dict(),
                    "step": i + 1,
                },
                folder / "tmp.pt",
            )
            (folder / "tmp.pt").replace(folder / "last.pt")
            with (folder / "log.jsonl").open("a") as f:
                print(json.dumps(row), file=f)
            trainlog = []
            while (
                int(
                    tr.subprocess.check_output(
                        [
                            "nvidia-smi",
                            "--query-gpu=temperature.gpu",
                            "--format=csv,noheader,nounits",
                        ]
                    ).splitlines()[0]
                )
                >= 85
            ):
                time.sleep(45)
            tick = time.monotonic()
    t.save(net.state_dict(), folder / "final.pt")
    (folder / "done").write_text(digest)


if __name__ == "__main__":
    for seed in [17, 42]:
        seq = plan(seed)
        for arm in arms:
            print("begin", seed, arm, flush=True)
            run(arm, seed, seq)
            t.cuda.empty_cache()
        del seq
