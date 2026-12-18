"""Joint scores, pair diagnostics and regional uncertainty on aligned dev cases."""

from spatial import *
from moment import load_weights
from localize import kernels, features, matrix


def crps(e, s):
    a = e / s
    return e * t.erf(a / 2**0.5) + s * (
        (2 / np.pi) ** 0.5 * (-0.5 * a.square()).exp() - np.pi**-0.5
    )


def run():
    params = pd.read_csv(here / "weights.csv").set_index(["seed", "lead", "method"])
    d, K, allowed, xy = geometry(False)
    ix, jx = t.where(t.triu(allowed & (d < 150), diagonal=1))
    bins = [0, 10, 25, 50, 100, 150, 250, 400, 800, 2000, 5000]
    with t.no_grad():
        ii, jj = t.where(t.triu(allowed, diagonal=1))
        groups = gpu(
            np.eye(len(np.unique(np.floor(xy / 250), axis=0)))[
                np.unique(np.floor(xy / 250), axis=0, return_inverse=True)[1].ravel()
            ]
        ).float()
        ids = t.bucketize(d[ii, jj], gpu(bins[1:]).float(), right=True)
        hot = t.nn.functional.one_hot(ids, len(bins) - 1).float()
        scores = []
        profiles = []
        cases = []
        checks = []
        _, _, ka, kb = kernels(False)
        for seed in [17, 42]:
            wa, wb = features(seed)
            pars = {k: load_weights(seed, k) for k in ["pooled", "varying"]}
            for name in sorted(layouts):
                e, s, f = dataset(seed, name, 0)
                for h in [0, 6]:
                    m = e[:, :, h].isfinite()
                    sig = s[:, :, h]
                    z = e[:, :, h].nan_to_num() / sig
                    R = correlation(f[:, :, h])
                    mask = m[:, ix] & m[:, jx]
                    n = mask.sum(-1).clamp_min(1)
                    both = (m[:, ii] & m[:, jj]).float()
                    counts = both.sum(0) @ hot
                    prod = z[:, ii] * z[:, jj]
                    emp = prod.sum(0) @ hot / counts
                    second = (
                        ((z[:, ii].square() + z[:, jj].square()) * both * 0.5).sum(0)
                        @ hot
                        / counts
                    )
                    u = z[:, ix]
                    v = z[:, jx]
                    a = sig[:, ix]
                    b = sig[:, jx]
                    y = u * a - v * b
                    for method in [
                        "independent",
                        "original",
                        "shift",
                        "kernel",
                        "hybrid",
                        "localized",
                        "pooled",
                        "varying",
                    ]:
                        if method == "independent":
                            A = K[0].expand_as(R)
                        elif method == "original":
                            A = R
                        elif method in pars:
                            ma, mb = pars[method]
                            A = matrix(f[:, :, h], ka, kb, ma[h], mb[h])
                        elif method == "localized":
                            A = matrix(f[:, :, h], ka, kb, wa[h], wb[h])
                        elif method == "shift":
                            A = R.roll(1, 0)
                        else:
                            A = mix(
                                gpu(params.loc[seed, h, method].values).float(), K, R
                            )
                        checks.append((A.diagonal(dim1=1, dim2=2) - 1).abs().max())
                        loss, err = nll(A, z, m)
                        checks.append(err.abs().max())
                        loss = (
                            loss
                            + (sig.log() * m).sum(-1) / m.sum(-1)
                            + 0.5 * np.log(2 * np.pi)
                        )
                        r = A[:, ix, jx].clamp(-0.99999, 0.99999)
                        sd = (a * a + b * b - 2 * r * a * b).clamp_min(0.0001).sqrt()
                        q = (u * u + v * v - 2 * u * v * r) / (1 - r * r)

                        def avg(val):
                            return (val * mask).sum(1) / n

                        result = [
                            loss,
                            avg(crps(y, sd)),
                            avg((y.abs() < 1.644854 * sd).float()),
                            avg(3.289708 * sd),
                            avg((q < 5.991465).float()),
                            avg((q + (1 - r * r).log()) * 0.5),
                        ]
                        for G in [groups, groups[:, :1] * 0 + 1]:
                            count = m.float() @ G
                            weights = m[:, :, None] * sig[:, :, None] * G
                            reg_sd = (weights * (A @ weights)).sum(1).clamp_min(
                                1e-7
                            ).sqrt() / count.clamp_min(1)
                            reg_e = ((sig * z) @ G) / count.clamp_min(1)
                            valid = count >= 5

                            def region(val):
                                return (val * valid).sum(1) / valid.sum(1).clamp_min(1)

                            result.extend(
                                [
                                    region(crps(reg_e, reg_sd)),
                                    region((abs(reg_e) < 1.644854 * reg_sd).float()),
                                    region(reg_sd),
                                    region(reg_e.square()),
                                ]
                            )
                        vals = t.stack(result, 1).cpu().numpy()
                        assert np.isfinite(vals).all()
                        scores.append([seed, name, h, method, *vals.mean(0)])
                        cases.append(vals)
                        pred = (A[:, ii, jj] * both).sum(0) @ hot / counts
                        for j, (count, x, y0) in enumerate(
                            t.stack([counts, emp, pred], 1).cpu().tolist()
                        ):
                            if count:
                                profiles.append(
                                    [
                                        seed,
                                        name,
                                        h,
                                        method,
                                        bins[j],
                                        bins[j + 1],
                                        int(count),
                                        x,
                                        y0,
                                        float(second[j]),
                                        x / float(second[j]),
                                    ]
                                )
                print(seed, name, flush=True)
        assert t.stack(checks).max() < 1e-4
    columns = "seed layout lead method nll diff_crps diff_cov diff_width ellipse pair_loss tile_crps tile_cov tile_sd tile_mse net_crps net_cov net_sd net_mse".split()
    df = pd.DataFrame(scores, columns=columns)
    df.to_csv(here / "scores.csv", index=False, float_format="%.7f")
    pd.DataFrame(
        profiles,
        columns="seed layout lead method lo hi count empirical predicted variance normalized".split(),
    ).to_csv(here / "profile.csv", index=False, float_format="%.7f")
    print(df.groupby(["lead", "method"]).mean(numeric_only=True).round(4).to_string())
    data = np.stack(cases).astype(float).reshape(2, 15, 2, 8, 180, -1)
    np.save(out / "scores.npy", data)
    rows = []
    draws = np.random.default_rng(891).multinomial(18, [1 / 18] * 18, 2000) / 18
    for h, lead in enumerate([0, 6]):
        for j, method in enumerate(
            [
                "independent",
                "original",
                "shift",
                "kernel",
                "hybrid",
                "localized",
                "pooled",
                "varying",
            ]
        ):
            if j == 1:
                continue
            delta = (data[:, :, h, j] - data[:, :, h, 1]).mean(1)
            block = delta.mean(0).reshape(18, 10, -1).mean(1)
            low, high = np.quantile(draws @ block, [0.025, 0.975], axis=0)
            for k, col in enumerate(columns[4:]):
                rows.append(
                    [
                        lead,
                        method,
                        col,
                        *delta.mean(1)[:, k],
                        block.mean(0)[k],
                        low[k],
                        high[k],
                    ]
                )
    pd.DataFrame(
        rows, columns="lead method metric seed17 seed42 diff lo hi".split()
    ).to_csv(here / "pairs.csv", index=False, float_format="%.7f")


if __name__ == "__main__":
    run()
