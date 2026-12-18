from screen import *
from scipy.special import ndtr
from blocks import draws


def arms(x, u, m, task):
    a = m[..., 3, :]
    l = a[..., :1]
    w = a[..., 1:7:2]
    r = a[..., 2:7:2]
    cat = lambda *args: np.concatenate(args, -1)
    base = x if task == "residual" else x[..., [0, 7]]
    yield "base", base
    for k, v in dict(
        local=l,
        west=cat(l, w),
        east=cat(l, r),
        symmetric=cat(l, (w + r) / 2),
        both=cat(l, w, r),
        reverse=cat(l, r, w),
        innovation=u,
        all=features(x, u, m)["all"],
    ).items():
        yield k, cat(base, v)


def errors(x, e, task):
    return e if task == "residual" else e + (x[..., :1] - x[..., :7])


def fit_scale(x, u, m, e):
    s = x[..., 7:]
    assert (s > 0).all()

    def edges(v, k):
        return np.quantile(v, np.arange(1, k) / k)

    cuts = [edges(s[..., j], 10) for j in range(7)]
    a = edges(u[..., 7], 4)
    b = edges(abs(m[..., 3, 0]), 4)

    def bins(x, u, m):
        i = np.stack(
            [np.searchsorted(t, x[..., 7 + j]) for j, t in enumerate(cuts)], -1
        )
        j = i * 4 + np.searchsorted(a, u[..., 7, None])
        return dict(
            scale=i,
            innovation=j,
            joint=j * 4 + np.searchsorted(b, abs(m[..., 3, 0, None])),
        )

    def factor(idx, z):
        ok = np.isfinite(z)
        return np.sqrt(
            (np.bincount(idx[ok], weights=z[ok] ** 2, minlength=160) + 200)
            / (np.bincount(idx[ok], minlength=160) + 200)
        )

    model = {
        k: [factor(i[..., j], (e / s)[..., j]) for j in range(7)]
        for k, i in bins(x, u, m).items()
    }

    def apply(x, u, m):
        yield "raw", x[..., 7:]
        for k, i in bins(x, u, m).items():
            yield k, x[..., 7:] * np.stack(
                [model[k][j][i[..., j]] for j in range(7)], -1
            )

    return apply, a[-1]


def score(e, s):
    z = e / s
    return dict(
        crps=s
        * (
            z * (2 * ndtr(z) - 1)
            + np.sqrt(2 / np.pi) * np.exp(-z * z / 2)
            - 1 / np.sqrt(np.pi)
        ),
        nll=0.5 * z * z + np.log(s) + 0.5 * np.log(2 * np.pi),
        cover90=(abs(z) <= 1.644853627),
        width90=3.289707254 * s,
        tail3=abs(z) > 3,
    )


def main():
    rows = []
    prob = []
    blocks = {}
    for seed in [17, 42]:
        X, U, M, E = [
            np.concatenate(v).astype(float)
            for v in zip(*(read(seed, k, "all") for k in keys))
        ]
        models = {}
        for task in ["evolution", "residual"]:
            for k, F in arms(X, U, M, task):
                if k != "reverse":
                    models[task, k] = ridge(
                        F.reshape(-1, F.shape[-1]), -errors(X, E, task).reshape(-1, 7)
                    )
        apply, cut = fit_scale(X, U, M, E)
        for key in keys:
            x, u, m, e = [v.astype(float) for v in read(seed, key, "dev")]
            assert e.shape == (180, 223, 7)

            def point(task, k, y):
                assert np.array_equal(np.isfinite(y), np.isfinite(e))
                h = np.nanmean(np.sqrt(np.nanmean(y * y, 0)), 0)
                rows.append([seed, key, int(key[-1]) * 10, task, k, *h, h[1:].mean()])
                blocks.setdefault((task, k), []).append(
                    np.stack(
                        [
                            np.nansum(y[..., 1:] ** 2, axis=(1, 2)),
                            np.isfinite(y[..., 1:]).sum((1, 2)),
                        ]
                    )
                )

            for task in ["evolution", "residual"]:
                y = errors(x, e, task)
                point(task, "raw", y)
                for k, f in arms(x, u, m, task):
                    point(
                        task,
                        k,
                        y + predict(models[task, "both" if k == "reverse" else k], f),
                    )
            for k, s in apply(x, u, m):
                scores = score(e, s)
                for subset, mask in [
                    ("all", np.isfinite(e)),
                    ("high", np.isfinite(e) & (u[..., 7, None] > cut)),
                ]:
                    for j in range(7):
                        ok = mask[..., j]
                        prob.append(
                            [
                                seed,
                                key,
                                k,
                                subset,
                                j,
                                ok.sum(),
                                ok.any(0).sum(),
                                *[v[..., j][ok].mean() for v in scores.values()],
                            ]
                        )
                for metric in ["crps", "nll"]:
                    v = scores[metric][..., 1:]
                    blocks.setdefault((metric, k), []).append(
                        np.stack([np.nansum(v, (1, 2)), np.isfinite(v).sum((1, 2))])
                    )
        print(seed, flush=True)
    df = pd.DataFrame(
        rows, columns="seed layout density task arm h0 h1 h2 h3 h4 h5 h6 future".split()
    )
    df.to_csv(here / "dev.csv", index=False)
    p = pd.DataFrame(
        prob,
        columns="seed layout arm subset lead n stations crps nll cover90 width90 tail3".split(),
    )
    p.to_csv(here / "prob.csv", index=False)
    print(df.pivot_table(index="arm", columns="task", values="future"))
    print(p[p.lead > 0].groupby(["subset", "arm"]).mean(numeric_only=True).to_string())
    boot = {}
    ci = []
    for (task, k), v in blocks.items():
        a, b = np.array(v).reshape(30, 2, 18, 10).sum(-1).transpose(1, 2, 0)
        val = (draws @ a) / (draws @ b)
        boot[task, k] = (
            np.sqrt(val) if task in ["evolution", "residual"] else val
        ).mean(1)
    for (task, k), v in boot.items():
        for ref in (
            ["raw", "base", "both", "east"]
            if task in ["evolution", "residual"]
            else ["raw", "scale"]
        ):
            ci.append(
                [task, k, ref, *np.percentile(v - boot[task, ref], [2.5, 50, 97.5])]
            )
    pd.DataFrame(ci, columns="metric arm reference low median high".split()).to_csv(
        here / "time_blocks.csv", index=False
    )


if __name__ == "__main__":
    main()
