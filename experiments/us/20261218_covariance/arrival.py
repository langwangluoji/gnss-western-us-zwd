"""New reference updates on nested 40% -> 80% layouts, only new t observations."""

from moment import *
from score import macro
from run import gd


def operators(loc, seed):
    d = t.cdist(
        loc[:, :2] * 1000,
        loc[:, :2] * 1000,
        compute_mode="donot_use_mm_for_euclid_dist",
    )
    elev = t.cdist(
        loc[:, :3] * loc.new_tensor([1000, 1000, 180]),
        loc[:, :3] * loc.new_tensor([1000, 1000, 180]),
        compute_mode="donot_use_mm_for_euclid_dist",
    )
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
    b = t.stack(
        [t.eye(len(d), device=d.device)]
        + [(-d / x).exp() for x in [15, 50, 150, 400]]
        + [(-elev / 80).exp()]
        + [(-((d / x) ** 2)).exp() for x in [30, 75, 200]]
    )
    wa, wb = load_weights(seed, "pooled")
    assert (wa - wa[0]).abs().max() < 1e-6 and (wb - wb[0]).abs().max() < 1e-6
    T = t.einsum("i,ijk->jk", wa[0], a)
    B = t.einsum("i,ijk->jk", wb[0], b)
    for A in [T, B]:
        assert (A.diagonal() - 1).abs().max() < 1e-5
        assert t.linalg.eigvalsh(A.double()).min() > -1e-4
    return T, B


def update(p, s, r, f, n, y, T, B):
    # Scale by predicted standard deviations. Covariance is for observed products.
    m = y.isfinite()
    innovation = ((y - p[:, n:, 0]) / s[:, n:, 0]).nan_to_num() * m
    v = (1 - f.square().sum(-1)).clamp_min(0.09).sqrt()
    u = v[:, n:, 0]
    shared = f[:, n:, 0]
    A = (shared @ shared.transpose(1, 2)) * T[n:, n:] + u[:, :, None] * u[
        :, None, :
    ] * B[n:, n:]
    A = A * m[:, :, None] * m[:, None, :] + t.diag_embed((~m).float())
    L, info = t.linalg.cholesky_ex(A)
    assert not info.any()
    w = t.cholesky_solve(innovation[..., None], L)
    local = v[:, :n] * t.cat([t.ones_like(r[:, :n, :1]), r[:, :n, 1:].cumprod(-1)], -1)
    C = (f[:, :n].flatten(1, 2) @ shared.transpose(1, 2)).reshape(len(y), n, 7, -1) * T[
        :n, None, n:
    ]
    C = C + local[..., None] * u[:, None, None, :] * B[:n, None, n:]
    C = C.flatten(1, 2) * m[:, None, :]
    shift = (C @ w).reshape(len(y), n, 7)
    shrink = (
        t.linalg.solve_triangular(L, C.transpose(1, 2), upper=False)
        .square()
        .sum(1)
        .reshape_as(shift)
    )
    assert shrink.max() <= 1.0001
    return p[:, :n] + s[:, :n] * shift, s[:, :n] * (1 - shrink).clamp_min(1e-7).sqrt()


@t.no_grad()
def run(start, end, warm):
    label = f"{start}_{end}_" + ("warm" if warm else "cold")
    t.backends.cuda.matmul.allow_tf32 = True
    records = []
    legacy = (start, end, warm) == (4, 8, False)
    for seed in (17, 42):
        net = joint.Model("joint").cuda().eval()
        path = joint.out / f"joint_{seed}" / "final.pt"
        assert sha(path) == manifest.loc[("joint", seed), "weights"]
        net.load_state_dict(t.load(path, map_location="cpu", weights_only=True))
        for key in sorted(k for k in layouts if k.endswith(f"_0.{start}")):
            full = key.replace(f"_0.{start}", f"_0.{end}")
            ids = gpu(layouts[key])
            new = gpu(sorted(set(layouts[full]) - set(layouts[key])))
            assert len(ids) + len(new) == len(layouts[full])
            assert set(groups[ids.cpu().numpy()]).isdisjoint(groups[new.cpu().numpy()])
            assert set(groups[new.cpu().numpy()]).isdisjoint(
                {site[i] for i in geom["dev_ids"]}
            )
            q = t.cat([obs.d, obs.g[new]])
            n = len(obs.d)
            T, B = operators(q, seed)
            outputs = {}

            def append(k, p, s):
                outputs.setdefault(k, []).append(t.stack([p, s], -1).cpu().numpy())

            for h in gpu(orig).split(6):
                pos = h[:, None, None] - int(hours[0])
                x = obs.read_history(pos, ids[:, None])
                y = obs.z[pos[:, 0], new]

                def predict(x, g, q):
                    mu, _, (sd, r, f) = net(
                        x,
                        g.expand(len(h), -1, -1),
                        q.expand(len(h), -1, -1),
                        t.ones_like(x[..., 0], dtype=t.bool),
                        h,
                    )
                    return mu * 45 + 80, sd, r, f

                if warm:
                    latest = obs.read_history(pos, new[:, None])
                    latest[..., -1] = float("nan")
                    p, s, r, f = predict(
                        t.cat([x, latest], 1), obs.g[t.cat([ids, new])], q
                    )
                else:
                    p, s, r, f = predict(x, obs.g[ids], q)
                append("old", p[:, :n], s[:, :n])
                t.backends.cuda.matmul.allow_tf32 = False
                for name, U, V in [
                    ("original", t.ones_like(T), t.eye(len(q), device=q.device)),
                    ("localized", T, B),
                    ("taper", T, t.eye(len(q), device=q.device)),
                ]:
                    append(name, *update(p, s, r, f, n, y, U, V))
                t.backends.cuda.matmul.allow_tf32 = True
                fresh = x.new_full((len(h), len(new), x.shape[-1]), float("nan"))
                if warm:
                    fresh = latest
                fresh[..., -1] = y
                append(
                    "direct",
                    *predict(t.cat([x, fresh], 1), obs.g[t.cat([ids, new])], obs.d)[:2],
                )
            outputs = {k: np.concatenate(a) for k, a in outputs.items()}
            ref = np.load(cache / f"{seed}_{key}_0.npz")
            target = ref["data"][:, :, 0, :7] - ref["errors"]
            big = np.load(cache / f"{seed}_{full}_0.npz")
            diff = (
                abs(outputs["direct"][..., 0] - big["data"][:, :, 0, :7])
                if warm
                else abs(outputs["old"][..., 0] - ref["data"][:, :, 0, :7])
            )
            print(seed, key, diff.mean(), diff.max(), flush=True)
            assert diff.mean() < 0.01 and diff.max() < 0.5
            big = np.load(cache / f"{seed}_{full}_0.npz")
            np.testing.assert_allclose(
                target, big["data"][:, :, 0, :7] - big["errors"], atol=0.0001
            )
            outputs["history"] = (
                big["data"][:, :, 0, :14]
                .reshape(*target.shape[:2], 2, 7)
                .swapaxes(-1, -2)
            )
            for name, pair in outputs.items():
                assert np.isfinite(pair).all() and (pair[..., 1] > 0).all()
                pair[..., 0] -= target
                h = macro(pair[None, ..., 0])
                records.append(
                    [seed, key, name, *h, h[1:].mean(), diff.mean(), diff.max()]
                )
            np.savez(
                out
                / (
                    f"arrive_{seed}_{key}.npz"
                    if legacy
                    else f"arrive_{label}_{seed}_{key}.npz"
                ),
                **outputs,
            )
    df = pd.DataFrame(
        records,
        columns="seed layout method h0 h1 h2 h3 h4 h5 h6 mean1_6 replay_mean replay_max".split(),
    )
    df.to_csv(here / ("arrival.csv" if legacy else f"arrival_{label}.csv"), index=False)
    print(df.groupby("method").mean(numeric_only=True).to_string())


if __name__ == "__main__":
    for start, end in [(4, 8), (2, 4), (1, 2), (6, 8)]:
        for warm in [True, False]:
            if (start, end, warm) == (4, 8, False):
                if (here / "arrival.csv").exists() and (
                    out / "arrive_17_20261210_0.4.npz"
                ).exists():
                    continue
            run(start, end, warm)
