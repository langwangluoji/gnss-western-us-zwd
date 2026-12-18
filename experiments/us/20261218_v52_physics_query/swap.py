"""Intervene on attention only, retaining hidden values and the start-point estimate."""

from evolve import current_only
from assess import *

target = out / "evolution"


@t.inference_mode()
def run():
    t.backends.cuda.matmul.allow_tf32 = True
    rows = []
    for seed in [17, 42]:
        net = Query("ray").cuda().eval()
        p = target / f"ray_{seed}.pt"
        assert (
            sha(p)
            == pd.read_csv(here / "evolution/weights.csv")
            .set_index(["arm", "seed"])
            .loc[("ray", seed), "sha"]
        )
        net.load_state_dict(t.load(p, weights_only=True, map_location="cpu"))
        for key in keys:
            grid, b, _ = current_only(key, seed, True)
            avg = t.cat(
                [net(g, x)[2] for g, x in zip(grid.split(1024), b.split(1024))]
            ).mean(0)
            grid, b, e = current_only(key, seed, False)

            def infer(override=None):
                return [
                    t.cat(z)
                    for z in zip(
                        *(
                            net(
                                grid[i : i + 1024],
                                b[i : i + 1024],
                                override=(
                                    None if override is None else override[i : i + 1024]
                                ),
                            )
                            for i in range(0, len(b), 1024)
                        )
                    )
                ]

            mu, sd, att = infer()
            orig = np.load(target / f"e_{seed}_{key}_ray.npy")
            np.testing.assert_allclose(
                (mu + e).cpu().numpy().reshape(orig.shape), orig, atol=0.0001
            )
            last = t.cat([avg.expand(223, -1, -1), att[:-223]])
            for mode, attn in [
                ("mean", avg.expand_as(att)),
                ("last", last),
                ("equal", t.ones_like(att) / 9),
            ]:
                u, s, _ = infer(attn)
                E = (e + u).cpu().numpy().reshape(orig.shape)
                np.save(target / f"e_{seed}_{key}_{mode}.npy", E)
                rows.append(
                    [seed, key, mode, *score(E, s.cpu().numpy().reshape(orig.shape))]
                )
    frame = pd.DataFrame(
        rows,
        columns="seed layout mode h0 h1 h2 h3 h4 h5 h6 future crps cov90 width nll".split(),
    )
    frame.to_csv(here / "swap.csv", index=False)
    print(frame.groupby("mode").future.mean(), flush=True)
    rows = []
    for d in densities:

        def stats(arm):
            arr = np.stack(
                [
                    np.load(target / f"e_{seed}_{key}_{arm}.npy")
                    for seed in [17, 42]
                    for key in keys
                    if key.endswith(f"0.{d}")
                ]
            )
            return summarise(arr.reshape(2, 3, 180, 223, 7))

        ray = stats("ray")
        for mode in ["mean", "last", "equal"]:
            rows.append((d, mode, [a - b for a, b in zip(ray, stats(mode))]))
    result = []
    for d in [0, *densities]:
        for mode in ["mean", "last", "equal"]:
            v, tm, sp = [
                np.mean(
                    [r[i] for k, name, r in rows if (not d or d == k) and mode == name],
                    axis=0,
                )
                for i in range(3)
            ]
            for j, h in enumerate(["now", "future", "h6"]):
                result.append(
                    [
                        d * 10,
                        mode,
                        h,
                        *v[:, j],
                        v[:, j].mean(),
                        *np.quantile(tm[:, j], [0.025, 0.975]),
                        *np.quantile(sp[:, j], [0.025, 0.975]),
                    ]
                )
    pd.DataFrame(
        result, columns="density ref lead seed17 seed42 delta tlo thi slo shi".split()
    ).to_csv(here / "swap_pairs.csv", index=False)


if __name__ == "__main__":
    run()
