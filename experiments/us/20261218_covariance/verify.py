"""Full covariance check and paired change in pooled MSE."""

from arrival import *


def verify():
    t.backends.cuda.matmul.allow_tf32 = False
    data = np.load(out / "17_20261210_0.4_0.npz")
    s, r, f = [gpu(data[k][:1, :12]).float() for k in ("sd", "rho", "f")]
    T, B = operators(obs.d[:12], 17)
    v = (1 - f.square().sum(-1)).sqrt()
    L = t.zeros((12, 7, 7), device=s.device)
    L[:, 0, 0] = 1
    for h in range(1, 7):
        L[:, h] = L[:, h - 1] * r[0, :, h, None]
        L[:, h, h] = (1 - r[0, :, h].square()).sqrt()

    def full(T, B):
        return (
            t.einsum("ihd,jkd,ij->ihjk", f[0], f[0], T)
            + t.einsum(
                "iha,jka,ij->ihjk", L * v[0, :, :, None], L * v[0, :, :, None], B
            )
        ).reshape(84, 84)

    R = full(T, B)
    base = full(t.ones_like(T), t.eye(12, device=s.device))
    assert (R.diag() - 1).abs().max() < 1e-5
    assert t.allclose(
        R.reshape(12, 7, 12, 7).diagonal(dim1=0, dim2=2),
        base.reshape(12, 7, 12, 7).diagonal(dim1=0, dim2=2),
        atol=1e-5,
    )
    eig = t.linalg.eigvalsh(R.double()).min().item()
    assert eig > 0
    K = R.double() * s.flatten().double()[:, None] * s.flatten().double()[None, :]
    y = s[:, 8:, 0].clone()
    y[:, 1] = float("nan")
    idx = [56, 70, 77]
    W = K[:56, idx] @ t.linalg.inv(K[idx][:, idx])
    mu, sd = update(s * 0, s, r, f, 8, y, T, B)
    err = max(
        (mu.flatten() - W @ y[y.isfinite()].double()).abs().max().item(),
        (sd.flatten() - (K[:56, :56] - W @ K[idx, :56]).diag().sqrt())
        .abs()
        .max()
        .item(),
    )
    assert err < 1e-4
    a, b = update(s * 0, s, r, f, 8, y.fill_(float("nan")), T, B)
    assert not a.any() and t.equal(b, s[:, :8])
    print("min eigenvalue, max deviation", eig, err)


if __name__ == "__main__":
    verify()
    files = pd.read_csv(here / "manifest.csv")
    assert len(files) == files.file.nunique() == 48
    rows = []
    for name, digest in files.values:
        assert sha(out / name) == digest
        with np.load(out / name) as z:
            e = z["old"][..., 0].astype(float)
            for method in ["original", "taper", "localized", "direct"]:
                a = z[method][..., 0].astype(float)
                for lead, ix in [
                    ("h0", [0]),
                    ("future", list(range(1, 7))),
                    ("h6", [6]),
                ]:
                    delta = (a - e)[..., ix]
                    cost = np.nanmean(delta**2)
                    gain = -2 * np.nanmean(e[..., ix] * delta)
                    assert np.isclose(cost - gain, np.nanmean((a * a - e * e)[..., ix]))
                    rows.append([name, method, lead, cost, gain, cost - gain])
    pd.DataFrame(rows, columns="file method lead cost gain net".split()).to_csv(
        here / "decomposition.csv", index=False
    )
