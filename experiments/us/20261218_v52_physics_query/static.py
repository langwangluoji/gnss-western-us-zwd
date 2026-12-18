"""Refit a prior on directions that only depends on forecast lead."""

from evolve import current_only, m, ev
from assess import summarise, np, pd, t


def run():
    home = m.here / "static"
    target = m.out / "static"
    home.mkdir(exist_ok=True)
    target.mkdir(exist_ok=True)
    evo = m.out / "evolution"
    m.here = home
    m.out = target
    m.arms = ["static"]
    m.load = current_only
    m.run()
    scores = []
    for seed in [17, 42]:
        net = m.Query("static").cuda().eval()
        net.load_state_dict(t.load(target / f"static_{seed}.pt", weights_only=True))
        with t.inference_mode():
            for key in m.keys:
                grid, b, e = current_only(key, seed, False)
                u, s, a = [
                    t.cat(z)
                    for z in zip(
                        *(net(g, x) for g, x in zip(grid.split(1024), b.split(1024)))
                    )
                ]
                assert (a - a[:1]).abs().max() < 1e-5
                E = (e + u).cpu().numpy().reshape(180, 223, 7)
                np.save(target / f"e_{seed}_{key}_static.npy", E)
                scores.append(
                    [seed, key, *ev.score(E, s.cpu().numpy().reshape(E.shape))]
                )
    df = pd.DataFrame(
        scores,
        columns="seed layout h0 h1 h2 h3 h4 h5 h6 future crps cov90 width nll".split(),
    )
    df.to_csv(home / "scores.csv", index=False)
    print("static", df.future.mean(), flush=True)
    stats = []
    for d in ev.densities:

        def load(folder, arm):
            return summarise(
                np.stack(
                    [
                        np.load(folder / f"e_{seed}_{key}_{arm}.npy")
                        for seed in [17, 42]
                        for key in m.keys
                        if key.endswith(f"0.{d}")
                    ]
                ).reshape(2, 3, 180, 223, 7)
            )

        stats.append([x - y for x, y in zip(load(evo, "ray"), load(target, "static"))])
    rows = []
    for j, d in enumerate([*ev.densities, 0]):
        v, tm, sp = stats[j] if d else [np.mean(x, axis=0) for x in zip(*stats)]
        for i, h in enumerate(["now", "future", "h6"]):
            rows.append(
                [
                    d * 10,
                    h,
                    *v[:, i],
                    v[:, i].mean(),
                    *np.quantile(tm[:, i], [0.025, 0.975]),
                    *np.quantile(sp[:, i], [0.025, 0.975]),
                ]
            )
    pd.DataFrame(
        rows, columns="density lead seed17 seed42 delta tlo thi slo shi".split()
    ).to_csv(home / "pairs.csv", index=False)


if __name__ == "__main__":
    run()
