"""PSD Schur localization and correlated station innovations. Fit on calibration only."""

from spatial import *


def kernels(fit):
    d, K, ok, xy = geometry(fit)
    a = t.stack(
        [
            t.ones_like(d),
            (-d / 100).exp(),
            (-d / 400).exp(),
            (-((d / 100) ** 2)).exp(),
            (-((d / 300) ** 2)).exp(),
            (-((d / 1000) ** 2)).exp(),
        ]
    )
    b = t.cat([K, t.stack([(-((d / x) ** 2)).exp() for x in [30, 75, 200]])], 0)
    return d, ok, a, b


def parts(f):
    r = f @ f.transpose(1, 2)
    u = (1 - r.diagonal(dim1=-2, dim2=-1)).clamp_min(0.09).sqrt()
    return r, u[:, :, None] * u[:, None, :]


def matrix(f, a, b, wa, wb):
    r, v = parts(f)
    return r * t.einsum("i,ijk->jk", wa, a) + v * t.einsum("i,ijk->jk", wb, b)


def fit(seed):
    d, ok, a, b = kernels(True)
    e, s, f = [
        t.cat(x) for x in zip(*(dataset(seed, key, 1) for key in sorted(layouts)))
    ]
    gen = t.Generator(device="cuda").manual_seed(187)
    rows = []
    pair = t.triu(ok, diagonal=1)
    mask = sum(
        [
            ((d >= l) & (d < r) & pair).float()
            / ((d >= l) & (d < r) & pair).sum().clamp_min(1)
            for l, r in [
                (0, 25),
                (25, 50),
                (50, 100),
                (100, 150),
                (150, 300),
                (300, 5000),
            ]
        ]
    )
    for h in range(7):
        m = e[:, :, h].isfinite()
        z = e[:, :, h].nan_to_num() / s[:, :, h]
        pa = t.zeros(len(a), device="cuda", requires_grad=True)
        pb = t.zeros(len(b), device="cuda", requires_grad=True)
        opt = t.optim.Adam([pa, pb], lr=0.08)
        errs = []
        for j in range(130):
            ix = t.randint(len(e), (64,), generator=gen, device="cuda")
            u = z[ix, :, None]
            v = u.transpose(1, 2)
            valid = m[ix]
            w = mask * valid[:, :, None] * valid[:, None, :]
            A = matrix(f[ix, :, h], a, b, pa.softmax(0), pb.softmax(0))
            r = A.clamp(-0.995, 0.995)
            score = (
                (u * u + v * v - 2 * r * u * v) / (1 - r * r) + (1 - r * r).log()
            ) * 0.5
            global_score, err = nll(A, z[ix], valid)
            errs.append(err)
            loss = (w * score).sum() / w.sum() + 0.10 * global_score.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        assert not t.cat(errs).any()
        rows.append([seed, h, *pa.softmax(0).tolist(), *pb.softmax(0).tolist()])
        print(seed, h, flush=True)
    return rows


def features(seed):
    df = pd.read_csv(here / "local.csv").set_index(["seed", "lead"])
    w = gpu(df.loc[seed].values).float()
    return w[:, :6], w[:, 6:]


if __name__ == "__main__":
    df = pd.DataFrame(
        fit(17) + fit(42),
        columns="seed lead constant exp100 exp400 gauss100 gauss300 gauss1000 independent exp15 exp50 exp150 exp400 terrain80 gauss30 gauss75 gauss200".split(),
    )
    df.to_csv(here / "local.csv", index=False)
