"""Match pooled standardized products, without changing any marginal distributions."""

from localize import *
from scipy.optimize import minimize


def estimate(seed):
    d, ok, a, b = kernels(True)
    bins = [0, 10, 25, 50, 100, 150, 250, 400, 800, 2000, 5000]
    i, j = t.where(t.triu(ok, 1))
    ix = t.bucketize(d[i, j], gpu(bins[1:]).float(), right=True)
    H = t.nn.functional.one_hot(ix, len(bins) - 1).float()
    zs = []
    for key in sorted(layouts):
        E, S, F = dataset(seed, key, 1)
        z = E / S
        u = (1 - F.square().sum(-1)).clamp_min(0.09).sqrt()
        rows = []
        for h in range(7):
            x = z[:, :, h]
            m = (x[:, i].isfinite() & x[:, j].isfinite()).float()
            x = x.nan_to_num()
            f = F[:, :, h]
            r = (f @ f.transpose(1, 2))[:, i, j]
            v = u[:, i, h] * u[:, j, h]
            counts = m.sum(0)
            rows.append(
                t.cat(
                    [
                        (counts @ H)[:, None],
                        ((x[:, i] * x[:, j]).sum(0) @ H)[:, None],
                        (((x[:, i].square() + x[:, j].square()) * m * 0.5).sum(0) @ H)[
                            :, None
                        ],
                        H.T @ ((r * m).sum(0)[:, None] * a[:, i, j].T),
                        H.T @ ((v * m).sum(0)[:, None] * b[:, i, j].T),
                    ],
                    1,
                )
            )
        zs.append(t.stack(rows).cpu().numpy())
    z = np.sum(zs, 0, dtype=float)
    X = z[:, :, 3:] / z[:, :, :1].clip(1)
    y = z[:, :, 1] / z[:, :, 2].clip(1)
    mask = z[:, :, 0] > 5000
    n = len(a)

    def solve(X, y):
        def fun(w):
            return np.mean((X @ w - y) ** 2) + 0.0001 * (w @ w)

        def jac(w):
            return 2 * X.T @ (X @ w - y) / len(y) + 0.0002 * w

        fit = minimize(
            fun,
            np.r_[np.ones(n) / n, np.ones(len(b)) / len(b)],
            jac=jac,
            bounds=[(0, 1)] * (n + len(b)),
            constraints=[
                dict(type="eq", fun=lambda w: w[:n].sum() - 1),
                dict(type="eq", fun=lambda w: w[n:].sum() - 1),
            ],
            method="SLSQP",
            options=dict(ftol=1e-11, maxiter=600),
        )
        assert fit.success
        return fit.x

    pooled = solve(X[mask], y[mask])
    return [
        [seed, h, kind, *w]
        for h in range(7)
        for kind, w in [
            ("pooled", pooled),
            ("varying", solve(X[h, mask[h]], y[h, mask[h]])),
        ]
    ]


def load_weights(seed, kind):
    df = pd.read_csv(here / "moments.csv")
    w = gpu(df[(df.seed == seed) & (df.method == kind)].iloc[:, 3:].values).float()
    return w[:, :6], w[:, 6:]


if __name__ == "__main__":
    pd.DataFrame(
        estimate(17) + estimate(42),
        columns=[
            "seed",
            "lead",
            "method",
            *pd.read_csv(here / "local.csv").columns[2:],
        ],
    ).to_csv(here / "moments.csv", index=False)
