"""Post-screen paired checks: local-only memory and retraining with a 24 h cap."""

from v32_screen import *


def main_checks():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    blocks = [block(i) for i in range(9)]
    logs, rows = [], []
    for variant in ["local_memory", "day_memory"]:
        if variant == "day_memory":
            for b in blocks:
                b[0][:, :, 5:] = 0
        for seed in [17, 42]:
            torch.manual_seed(seed)
            net = ScaleGraph(
                "gnss_memory" if variant == "day_memory" else variant
            ).cuda()
            trace = fit(net, seed, blocks[:6])
            torch.save(net.state_dict(), CACHE / f"{variant}_{seed}.pt")
            result = evaluate(net.eval(), blocks[6:], seed, variant)
            rows.extend(result)
            logs.extend(
                dict(model=variant, seed=seed, step=(i + 1) * 200, loss=x)
                for i, x in enumerate(trace)
            )
            pd.DataFrame(logs).to_csv(OUT / "checks_training.csv", index=False)
            pd.DataFrame(rows).to_csv(OUT / "checks.csv", index=False)
            print(
                variant,
                seed,
                trace[[0, -1]],
                pd.DataFrame(result).groupby("h").site.mean().round(3).tolist(),
                flush=True,
            )


if __name__ == "__main__":
    main_checks()
