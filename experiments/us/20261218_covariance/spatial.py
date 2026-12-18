"""Marginal-preserving spatial correlation controls. Fit only internal calibration sites."""

from factors import *
from scipy.spatial.distance import cdist

t.backends.cuda.matmul.allow_tf32 = False
table = pd.read_csv(here / "replay.csv").set_index(["seed", "layout", "fit"])


def dataset(seed, name, fit):
    p = out / f"{seed}_{name}_{fit}.npz"
    assert sha(p) == table.loc[seed, name, fit].factor_sha
    a = np.load(p)
    if fit:
        assert max(a["ends"]) + 6 < 429528
    else:
        np.testing.assert_array_equal(a["ends"], orig)
    return tuple(gpu(a[k]).float() for k in ("error", "sd", "f"))


def geometry(fit):
    loc = geom["train"][cal] if fit else geom["dev"]
    labels = (
        geom["train_groups"][cal]
        if fit
        else np.array([site[k] for k in geom["dev_ids"]])
    )
    xy = loc[:, :2].astype(float) * 1000
    d = gpu(cdist(xy, xy)).float()
    geo = gpu(np.c_[xy, loc[:, 2] * 3 * 60]).float()
    elevated = t.cdist(geo, geo, compute_mode="donot_use_mm_for_euclid_dist")
    K = t.stack(
        [t.eye(len(loc), device="cuda")]
        + [(-d / k).exp() for k in [15, 50, 150, 400]]
        + [(-elevated / 80).exp()]
    )
    return d, K, gpu(labels[:, None] != labels[None]), xy


def correlation(f):
    return f @ f.transpose(1, 2) + t.diag_embed(1 - f.square().sum(-1))


def mix(weights, K, R):
    return weights[0] * R + t.einsum("k,kij->ij", weights[1:], K)


def nll(r, z, m):
    A = r * m[:, :, None] * m[:, None, :] + t.diag_embed((~m).float())
    L, err = t.linalg.cholesky_ex(A)
    u = t.linalg.solve_triangular(L, z.unsqueeze(-1), upper=False).squeeze(-1)
    return (
        0.5 * u.square().sum(-1) + L.diagonal(dim1=-2, dim2=-1).log().sum(-1)
    ) / m.sum(-1).clamp_min(1), err


def fit_weights(seed):
    _, K, _, _ = geometry(True)
    e, s, f = [
        t.cat(a) for a in zip(*(dataset(seed, key, 1) for key in sorted(layouts)))
    ]
    assert e.shape[:2] == (1800, 120)
    gen = t.Generator(device="cuda").manual_seed(318)
    rows = []
    for h in [0, 6]:
        mask = e[:, :, h].isfinite()
        z = e[:, :, h].nan_to_num() / s[:, :, h]
        for kind in ["kernel", "hybrid"]:
            params = t.zeros(
                6 if kind == "kernel" else 7, device="cuda", requires_grad=True
            )
            opt = t.optim.Adam([params], lr=0.085)

            def weights():
                w = params.softmax(0)
                return t.cat([w.new_zeros(1), w]) if kind == "kernel" else w

            errors = []
            for j in range(120):
                ix = t.randint(1800, (80,), generator=gen, device="cuda")
                R = correlation(f[ix, :, h])
                w = weights()
                score, err = nll(mix(w, K, R), z[ix], mask[ix])
                errors.append(err)
                opt.zero_grad()
                score.mean().backward()
                opt.step()
            assert not t.cat(errors).any()
            w = weights().detach()
            assert w.isfinite().all() and abs(w.sum() - 1) < 1e-5
            rows.append([seed, h, kind, *w.tolist()])
            print(seed, h, kind, w.tolist(), flush=True)
    return rows


def inspect():
    rows = []
    for seed in [17, 42]:
        rows.extend(fit_weights(seed))
    pd.DataFrame(
        rows,
        columns="seed lead method learned diagonal km15 km50 km150 km400 terrain80".split(),
    ).to_csv(here / "weights.csv", index=False)


if __name__ == "__main__":
    inspect()
