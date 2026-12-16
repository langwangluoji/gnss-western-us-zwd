"""Sensitivity analysis only. Retain all original early-stop checkpoints."""

from dual_train import *
from duration import Duration
from dual import Dual
from audit import bootstrap

dest = root / "p12_stepcheck"
dest.mkdir(exist_ok=True)


def extend(arm, plan):
    seed = 42
    t.manual_seed(seed)
    net = (Dual(arm) if arm == "dualauto" else Duration(arm)).cuda()
    opt = t.optim.AdamW(net.parameters(), fused=True)
    checkpoint = t.load(
        out / f"{arm}_42/last.pt", map_location="cpu", weights_only=True
    )
    assert checkpoint["step"] == 23000 and checkpoint["variant"] == arm
    net.load_state_dict(checkpoint["net"])
    opt.load_state_dict(checkpoint["opt"])
    start = 23000
    wait = 0
    cur = [a[0].clone() for a in plan]

    def fb():
        opt.zero_grad(set_to_none=True)
        args, y = batch(*cur)
        pred, r, params = net(*args)
        mode = {"balance": "physical", "damp": "smooth"}.get(arm, arm)
        loss = (
            sum(
                objective(
                    pred[i : i + 1],
                    r[i : i + 1],
                    y[i : i + 1],
                    args[2][i : i + 1],
                    mode,
                )
                for i in range(2)
            )
            * 0.5
        )
        loss = loss + 0.035 * composite(pred, params, y, args[2])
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
    n = len(plan[0])
    for j in range(start, n):
        if wait >= 4:
            break
        for dst, src in zip(cur, plan):
            dst.copy_(src[j])
        opt.param_groups[0]["lr"] = (
            0.0003
            * min((j + 1) / 500, 1)
            * (0.05 + 0.475 * (1 + math.cos(math.pi * j / 40000)))
        )
        graph.replay()
        opt.step()
        step = j + 1
        if step % 100 == 0:
            assert np.isfinite(float(loss) + float(norm))
        if step % 1000 and step < n:
            continue
        print(arm, step, float(loss), flush=True)
        while (
            int(
                subprocess.check_output(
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
    t.save(net.state_dict(), dest / f"{arm}_42.pt")
    e = evaluate(net, True)
    np.savez(dest / f"{arm}_42.npz", errors=e, origins=orig, layouts=layouts)


if __name__ == "__main__":
    plan = schedule(42, 27000)
    runs = list(csv.DictReader(Path(__file__).with_name("runs.csv").open()))
    rows = []
    blocks = {}
    for arm in ["dual168", "dual72", "dualauto", "dualshared", "dual24", "dual336"]:
        scores = []
        vs = []
        for seed, step in [(17, 26000), (42, 27000)]:
            path = out / f"{arm}_{seed}" / "errors.npz"
            current = next(
                int(r["selected"])
                for r in runs
                if r["arm"] == arm and int(r["seed"]) == seed
            )
            if current != step:
                assert seed == 42 and current == 19000
                path = dest / f"{arm}_42.npz"
                if not path.exists():
                    extend(arm, plan)
                    t.cuda.empty_cache()
            x = np.load(path)
            assert np.array_equal(x["origins"], orig) and np.array_equal(
                x["layouts"], layouts
            )
            e = x["errors"][1::3]
            assert np.array_equal(
                np.isfinite(e),
                np.isfinite(
                    np.load(out / f"dual168_{seed}/errors.npz")["errors"][1::3]
                ),
            )
            rm = macro(e)
            scores.append(
                np.r_[
                    rm[0],
                    rm[1:].mean(),
                    rm[6],
                    macro(e[..., 6] - e[..., 0]),
                    np.nanmean(e[..., 6]),
                ]
            )
            vs.append(bootstrap(e))
        blocks[arm] = np.mean(vs, 0)
        delta = (blocks[arm] - blocks["dual168"])[:, 1]
        rows.append(
            [
                arm,
                *np.mean(scores, 0),
                scores[0][1],
                scores[1][1],
                delta[0],
                *np.quantile(delta[1:], [0.025, 0.975]),
            ]
        )
        print(rows[-1], flush=True)
    with Path(__file__).with_name("matched.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            "arm h0 mean1_6 h6 delta6 bias6 mean17 mean42 diff168 lower upper".split()
        )
        w.writerows(rows)
