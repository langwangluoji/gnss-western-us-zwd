"""Run after the pilot; add matched pure-GNSS memory controls and inference interventions."""

from v32_screen import *


@torch.no_grad()
def truncate(net, blocks, seed, arm):
    rows = []
    for k, (x, y, g, q, edge, t, i, j, d) in enumerate(blocks):
        for h in (0, 6):
            for keep in (11, 8, 5, 3):
                z = x.clone()
                z[:, :, keep:] = 0
                outputs = [
                    net(v, g, q, edge, s, torch.full_like(s, h), True)
                    for v, s in zip(z.split(16), t.split(16))
                ]
                pred, bg, res, wt = [torch.cat(a).cpu().numpy() for a in zip(*outputs)]
                err = pred * STD + MEAN - y[:, :, h].cpu().numpy()
                n = np.isfinite(err).sum(0)
                macro = np.sqrt(np.nansum(err**2, 0)[n > 0] / n[n > 0]).mean()
                weights = wt.mean((0, 1))
                rows.append(
                    dict(
                        model=arm,
                        layout=k,
                        h=h,
                        seed=seed,
                        history={11: 720, 8: 168, 5: 24, 3: 6}[keep],
                        macro=macro,
                        recent=weights[:3].sum(),
                        day=weights[3:5].sum(),
                        week=weights[5:8].sum(),
                        month=weights[8:].sum(),
                    )
                )
    return rows


def controls():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    blocks = [block(i) for i in range(9)]
    logs, rows, diag = [], [], []
    for seed in (17, 42):
        torch.manual_seed(seed)
        arm = "gnss_memory"
        net = ScaleGraph(arm).cuda()
        trace = fit(net, seed, blocks[:6])
        torch.save(net.state_dict(), CACHE / f"{arm}_{seed}.pt")
        logs.extend(
            dict(model=arm, seed=seed, step=(i + 1) * 200, loss=x)
            for i, x in enumerate(trace)
        )
        result = evaluate(net.eval(), blocks[6:], seed, arm)
        rows.extend(result)
        print(
            seed,
            trace[[0, -1]],
            pd.DataFrame(result).groupby("h").site.mean().round(3).tolist(),
            flush=True,
        )
        for arm in ["split", "tp", "gnss_memory", "memory", "full"]:
            net = ScaleGraph(arm).cuda()
            for _ in range(120):
                if (CACHE / f"{arm}_{seed}.pt").exists():
                    break
                time.sleep(2)
            net.load_state_dict(
                torch.load(CACHE / f"{arm}_{seed}.pt", weights_only=True)
            )
            diag.extend(truncate(net.eval(), blocks[6:], seed, arm))
    pd.DataFrame(diag).to_csv(OUT / "history.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "extra.csv", index=False)
    pd.DataFrame(logs).to_csv(OUT / "extra_training.csv", index=False)


if __name__ == "__main__":
    controls()
