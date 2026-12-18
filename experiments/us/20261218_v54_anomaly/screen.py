"""Temporal screening within calibration stations, plus physical-group holdout."""

from signals import *
import warnings

warnings.filterwarnings("ignore", message="Mean of empty slice")


def features(x, u, m):
    return {
        "level": m[..., 0, 1:],
        "anomaly": m[..., 1, :],
        "delta1": m[..., 2, :],
        "delta3": m[..., 3, :],
        "delta6": m[..., 4, :],
        "innovation": u,
        "local": m[..., 1:, 0],
        "all": np.concatenate([m.reshape(*x.shape[:2], -1)[..., 1:], u], -1),
    }


def ridge(X, Y):
    mu = X.mean(0)
    s = X.std(0).clip(0.01)
    Z = np.c_[(X - mu) / s, np.ones(len(X))]
    B = []
    for j in range(Y.shape[-1]):
        ok = np.isfinite(Y[:, j])
        z = Z[ok]
        B.append(
            np.linalg.solve(
                z.T @ z + len(z) * 0.015 * np.eye(z.shape[1]), z.T @ Y[ok, j]
            )
        )
    return mu, s, np.stack(B, 1)


def predict(model, x):
    mu, s, b = model
    return (x - mu) / s @ b[:-1] + b[-1]


def screen():
    rows = []
    physical = np.unique(groups[cal])
    fold = np.random.default_rng(54).permutation(len(physical)) % 4
    fold = fold[np.searchsorted(physical, groups[cal])]
    for seed in [17, 42]:

        def stack(part):
            return [
                np.concatenate(v).astype(float)
                for v in zip(*(read(seed, k, part) for k in keys))
            ]

        x, u, m, e = stack("early")
        v, vu, vm, ve = stack("late")
        f = features(x, u, m)
        vf = features(v, vu, vm)
        for task in ["evolution", "residual"]:
            # h0 is a reconstruction, never a target measurement.
            X, V = (x, v) if task == "residual" else (x[..., [0, 7]], v[..., [0, 7]])
            Y = e if task == "residual" else e + x[..., :1] - x[..., :7]
            E = ve if task == "residual" else ve + v[..., :1] - v[..., :7]
            for k in ["base", *f]:
                F = X if k == "base" else np.concatenate([X, f[k]], -1)
                G = V if k == "base" else np.concatenate([V, vf[k]], -1)
                for cross in [False, True]:
                    err = np.full_like(E, np.nan)
                    for i in range(4 if cross else 1):
                        idx = (fold == i) if cross else np.ones(len(fold), bool)
                        keep = ~idx if cross else idx
                        model = ridge(
                            F[:, keep].reshape(-1, F.shape[-1]),
                            -Y[:, keep].reshape(-1, 7),
                        )
                        err[:, idx] = E[:, idx] + predict(model, G[:, idx])
                    h = np.nanmean(np.sqrt(np.nanmean(err**2, 0)), 0)
                    rows.append(
                        [
                            seed,
                            task,
                            "time+group" if cross else "time",
                            k,
                            *h,
                            h[1:].mean(),
                        ]
                    )
            print(seed, task, flush=True)
    df = pd.DataFrame(
        rows, columns="seed task holdout feature h0 h1 h2 h3 h4 h5 h6 future".split()
    )
    df.to_csv(here / "screen.csv", index=False)
    print(
        df.pivot_table(
            index="feature", columns=["holdout", "task"], values="future"
        ).round(5)
    )


if __name__ == "__main__":
    screen()
