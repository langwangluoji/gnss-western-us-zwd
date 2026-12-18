from evaluate import *
from scipy.special import stdtr, beta, gammaln, stdtrit
from scipy.optimize import minimize_scalar


def nll(z, d):
    return (
        0.5 * np.log(np.pi * (d - 2))
        + gammaln(d / 2)
        - gammaln((d + 1) / 2)
        + (d + 1) / 2 * np.log1p(z * z / (d - 2))
    )


def student(e, s, d):
    scale = s * np.sqrt((d - 2) / d)
    z = e / scale
    logp = nll(e / s, d) + np.log(s)
    c = 2 * np.sqrt(d) / (d - 1) * beta(0.5, d - 0.5) / beta(0.5, d / 2) ** 2
    crps = scale * (
        z * (2 * stdtr(d, z) - 1)
        + 2 * (d + z * z) / (d - 1) * np.exp(-logp) * scale
        - c
    )
    return dict(
        crps=crps,
        nll=logp,
        **{
            name + str(k): v
            for k in [90, 99]
            for name, v in [
                ("cover", abs(z) <= stdtrit(d, 0.5 + k / 200)),
                ("width", 2 * scale * stdtrit(d, 0.5 + k / 200)),
            ]
        },
    )


def run():
    rows = []
    diff = []
    for seed in [17, 42]:
        z = np.concatenate(
            [e / x[..., 7:] for x, u, m, e in (read(seed, k, "all") for k in keys)]
        ).astype(float)
        ds = []
        for j in range(7):
            a = z[..., j]
            a = a[np.isfinite(a)]
            res = minimize_scalar(
                lambda d: nll(a, d).mean(), bounds=(3, 60), method="bounded"
            )
            assert res.success
            ds.append(res.x)
        print(seed, ds, flush=True)
        for key in keys:
            x, u, m, e = read(seed, key, "dev")
            for j, d in enumerate(ds):
                y = e[..., j].astype(float)
                s = x[..., 7 + j].astype(float)
                g = score(y, s)
                g.update(cover99=abs(y) <= 2.5758293 * s, width99=5.1516586 * s)
                t = student(y, s, d)
                for k, v in [("normal", g), ("student", t)]:
                    rows.append(
                        [
                            seed,
                            key,
                            int(key[-1]) * 10,
                            j,
                            k,
                            d if k == "student" else np.nan,
                            *[v[name][np.isfinite(y)].mean() for name in t],
                        ]
                    )
                if j:
                    diff.append(
                        np.stack(
                            [
                                np.nan_to_num(t[name] - g[name]).sum(1)
                                for name in ["crps", "nll"]
                            ]
                            + [np.isfinite(y).sum(1)]
                        )
                    )
    df = pd.DataFrame(
        rows, columns=["seed", "layout", "density", "lead", "law", "df", *t.keys()]
    )
    df.to_csv(here / "tails.csv", index=False)
    print(df[df.lead > 0].groupby("law").mean(numeric_only=True).to_string())
    a, b, c = np.array(diff).reshape(-1, 3, 18, 10).sum(-1).transpose(1, 2, 0)
    ci = np.percentile(
        np.stack([((draws @ v) / (draws @ c)).mean(1) for v in (a, b)]),
        [2.5, 50, 97.5],
        axis=1,
    )
    pd.DataFrame(ci, columns=["crps", "nll"], index=["low", "median", "high"]).to_csv(
        here / "tail_blocks.csv"
    )
    print(ci)


if __name__ == "__main__":
    run()
