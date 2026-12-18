"""Incremental log-scale information, Gaussian NLL with fixed forecast mean."""

from projection import dest, keys, read, np, pd
from scipy.optimize import minimize

results = []
for seed in (17, 42):
    for density in (10, 20, 40, 60, 80):

        def stack(part):
            records = [read(seed, k, part) for k in keys if int(k[-1]) * 10 == density]
            return [
                np.concatenate([r[i] for r in records]).astype(float) for i in (0, 3)
            ]

        X, E = stack("all")
        V, Y = stack("dev")
        for h in range(1, 7):

            def data(x, e):
                ok = np.isfinite(e[..., h])
                return np.log(x[..., [7 + h, 7]][ok]), e[..., h][ok]

            a, b = data(X, E)
            c, d = data(V, Y)

            def nll(z, y):
                return z + 0.5 * y * y * np.exp(-2 * z) + 0.5 * np.log(2 * np.pi)

            row = [seed, density, h, nll(c[:, 0], d).mean()]
            for j in (1, 2):

                def design(x):
                    return np.column_stack(
                        [np.ones(len(x)), x[:, :j] - a[:, :j].mean(0)]
                    )

                M = design(a)

                def loss(w):
                    z = M @ w
                    return nll(z, b).mean(), M.T @ (1 - b * b * np.exp(-2 * z)) / len(b)

                fit = minimize(
                    loss,
                    np.array([a[:, 0].mean(), 1.0, 0.0])[: j + 1],
                    jac=True,
                    method="L-BFGS-B",
                )
                assert fit.success
                row.append(nll(design(c) @ fit.x, d).mean())
            results.append(row)
p = pd.DataFrame(
    results, columns="seed density lead raw lead_only with_initial".split()
)
p["delta"] = p.with_initial - p.lead_only
p.to_csv(dest / "scale.csv", index=False)
print(p.groupby("lead").mean())
print(p.groupby("density").delta.mean())
