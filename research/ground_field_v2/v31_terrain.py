"""Frozen mean. Run with large (same time sampling as v31_meteo)."""

from research.ground_field_v2.v31_meteo import *
from research.ground_field_v2 import v31_signal

dest = out.with_name("20261214_terrain")
dest.mkdir(exist_ok=True)
v31_signal.dest = dest
device = "cuda"


def tensor(x):
    return torch.as_tensor(x, device=device, dtype=torch.float32)


def pack(ks, G, clock, lag=0):
    train = np.load(data / "train.npy", mmap_mode="r")
    result = []
    for key in ks:
        c = np.array(layouts[key])
        assert set(c) <= set(split["fit"])
        S = geo["train"][c]
        diff = (S[None, :, :2] - G[:, None, :2]) * 1000
        d = np.linalg.norm(diff, axis=-1)
        ids = np.argsort(d, axis=1)[:, :32]
        ii = np.arange(len(G))[:, None]
        dr = diff[ii, ids]
        gap = np.abs(S[ids, 2] - G[:, None, 2]) * 3
        t = clock[:, None] - hours[0]
        assert t.min() >= 24 + lag
        raw = []
        for col, unit, center in [(0, 50, 80), (1, 10, 288), (2, 100, 917)]:
            p = t - (lag if col else 0)
            a = train[p, c, col]
            v = (a - train[p - 6, c, col]) / [15, 5, 4][col]
            u = (a - train[p - 24, c, col]) / [25, 7, 7][col]
            raw.append(np.stack([(a - center) / unit, v, u, v * v], -1))
        z = np.stack(raw, -2)[:, ids]
        # Independent missingness of each statistic
        result.append((dr, gap, z))
    dr, gap, z = [np.stack(r) for r in zip(*result)]
    return tensor(dr), tensor(gap), tensor(z), tensor(G)


class Head(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.gate = nn.Sequential(nn.Linear(20, 24), nn.SiLU(), nn.Linear(24, 7))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)
        self.net = nn.Sequential(nn.Linear(16, 24), nn.SiLU(), nn.Linear(24, 5))
        if arm in (6, 9, 10, 14):
            self.cov_scale = nn.Linear(20, 1)
            nn.init.zeros_(self.cov_scale.weight)
            nn.init.zeros_(self.cov_scale.bias)

    def forward(self, pack, ix):
        dr, gap, z, G = pack
        l, t, q, h = ix
        xy = dr[l, q]
        dz = gap[l, q]
        val = z[l, t, q]
        valid = val.isfinite()
        val = val.nan_to_num()
        d = xy.norm(dim=-1)

        def pool(w):
            w = w.unsqueeze(-1) * valid
            return ((w * val).sum(1) / w.sum(1).clamp_min(1.0e-15)).flatten(1)

        dist = d.masked_fill(~valid[:, :, 0, 0], 1.0e5)
        near = dist.argmin(1)
        base = torch.stack(
            [
                torch.log1p(dist.min(1).values.clamp_max(1000) / 50),
                dz.gather(1, near[:, None])[:, 0],
                h / 6,
                G[q, 2] * 3,
            ],
            1,
        )
        topo = G[q, 3:][:, [0, 1, 2, 4]]
        context = pool(torch.exp(-d[:, :, None] / 75))
        stage = 10 if self.arm == 14 else self.arm
        if self.arm == 14:
            topo = topo * 0
        if getattr(self, "permute", False):
            topo = G[torch.as_tensor(self.order, device=device)[q], 3:][:, [0, 1, 2, 4]]
        gate_input = torch.cat(
            [base, topo * int(stage >= 3), context * int(stage in (5, 6, 8, 9, 10))], 1
        )
        gate = self.gate(
            torch.cat([base, topo, context * 0], 1) if stage == 10 else gate_input
        )
        slopes = gate[:, :3] if stage >= 2 else gate[:, :1].expand(-1, 3)
        lengths = 75 * torch.exp(
            1.6 * torch.tanh(slopes) * int(stage >= 1 and stage != 9)
        )
        energy = d[:, :, None] / lengths[:, None, :]
        if stage in (3, 4, 5, 6, 10) and not getattr(self, "nogap", False):
            energy = energy + dz[:, :, None] * torch.sigmoid(gate[:, 3:6])[:, None, :]
        if stage in (4, 5, 6):
            along = (xy * topo[:, None, :2]).sum(-1) / topo[:, :2].norm(
                dim=1
            ).clamp_min(0.05)[:, None]
            directional = 2 * (along / d.clamp_min(0.01)).square() - 1
            energy = energy * torch.exp(
                0.6 * gate[:, 6, None, None].tanh() * directional[:, :, None]
            )
        feature = torch.cat([base, pool(torch.exp(-energy.clamp_max(32)))], 1)
        if stage == -1:
            feature = torch.cat([feature[:, :8], torch.zeros_like(feature[:, 8:])], 1)
        raw = self.net(feature)
        if stage == -2:
            no_p = self.net(
                torch.cat([feature[:, :12], torch.zeros_like(feature[:, 12:])], 1)
            )
            raw = torch.cat([no_p[:, :3], raw[:, 3:4], no_p[:, 4:]], 1)
        amp = 0.25 + 6 * nn.functional.softplus(raw)
        factor = (
            torch.exp(0.8 * self.cov_scale(gate_input).squeeze(-1).tanh())
            if stage in (6, 9, 10)
            else torch.ones_like(base[:, 0])
        )
        return amp, lengths, factor


def kernel(d, u, v):
    # Paciorek-Schervish exponential, 2-D
    r = ((u.square() + v.square()) * 0.5).clamp_min(1e-7)
    return (u * v / r)[:, None] * torch.exp(
        -d[:, None] / (r.sqrt()[:, None] * tensor(ranges))
    )


def train_head(arm, pack, e):
    torch.manual_seed(314)
    net = Head(arm).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    i, j, d = pairs(g, 50)
    delta = e[:, :, i] - e[:, :, j]
    rng = np.random.default_rng(314)
    valid = np.flatnonzero(np.isfinite(e))
    good = np.flatnonzero(np.isfinite(delta))

    def loss(z, var):
        var = var.clamp_min(0.01)
        return (var.log() + z.square() / var).mean()

    for step in range(650):
        ix = np.unravel_index(rng.choice(valid, 768), e.shape)
        a, b, p, h = np.unravel_index(rng.choice(good, 768), delta.shape)
        ixall = tuple(
            torch.as_tensor(np.concatenate([v, r, s]), device=device)
            for v, r, s in zip(ix, (a, b, i[p], h), (a, b, j[p], h))
        )
        amp, _, factor = net(pack, ixall)
        m, u, v = amp.chunk(3)
        _, f1, f2 = factor.chunk(3)
        cov = (u[:, :4] * v[:, :4] * kernel(tensor(d[p]), f1, f2)).sum(1)
        obj = loss(tensor(e[ix]), m.square().sum(1)) + loss(
            tensor(delta[a, b, p, h]), (u.square() + v.square()).sum(1) - 2 * cov
        )
        opt.zero_grad()
        obj.backward()
        opt.step()
    assert torch.isfinite(obj)
    return net.eval()


if __name__ == "__main__" and "train" in sys.argv:
    packfit = pack(keys, g, times)
    for seed in seeds:
        e = np.stack([np.load(cache / f"wide_{seed}_{k}.npy") for k in keys])
        for arm in ([14] if "extra" in sys.argv else [*range(11), 14]):
            net = train_head(arm, packfit, e)
            torch.save(net.state_dict(), cache / f"terrain_{seed}_{arm}.pt")
            print(seed, arm, flush=True)


@torch.no_grad()
def infer(net, p, shape):
    vals = []
    for ix in range(0, np.prod(shape), 8192):
        idx = tuple(
            torch.as_tensor(v, device=device)
            for v in np.unravel_index(
                np.arange(ix, min(ix + 8192, np.prod(shape))), shape
            )
        )
        vals.append(
            torch.cat([v.reshape(len(idx[0]), -1) for v in net(p, idx)], 1)
            .cpu()
            .numpy()
        )
    return np.concatenate(vals).reshape(*shape, 9)


def masks():
    return dict(
        flat=dg[:, 5] < 0.4,
        rough=dg[:, 5] >= 0.8,
        coast=dg[:, -1] < 0.1,
        high=dg[:, 2] >= 0.5,
    )


def evaluate(arms, dens, tag, lag=0):
    rows = []
    strata = []
    lens = []
    rep = defaultdict(list)
    for seed in seeds:
        ec = np.stack([errors(seed, k, False) for k in primary])
        x, z, _ = inputs(primary, False, seed)
        local = component(ec, altitude(np.concatenate([x, z], -1), cg), cg, "crps")
        for den in dens:
            ks = [k for k in layouts if k.endswith(str(den))]
            e = np.stack([errors(seed, k, True) for k in ks]).astype(float)
            p = pack(ks, dg, td, lag)
            x, z, _ = inputs(ks, True, seed)
            i, j, d = pairs(dg, 50)
            K = np.exp(-d[:, None] / ranges)
            b, B = local(altitude(np.concatenate([x, z], -1), dg), i, j, K)
            bcov = B * b[:, :, i] * b[:, :, j]
            for arm in arms:
                source = {11: 3, 12: 10, 13: 10}.get(arm, arm)
                net = Head(source).cuda().eval()
                if arm in (11, 12):
                    net.permute = True
                    net.order = np.random.default_rng(312).permutation(len(dg))
                net.load_state_dict(
                    torch.load(cache / f"terrain_{seed}_{source}.pt", weights_only=True)
                )
                if arm == 13:
                    net.nogap = True
                A = infer(net, p, e.shape)
                assert np.isfinite(A).all()
                var = 0.5 * ((A[..., :5] ** 2).sum(-1) + b * b)
                name = "A" + str(arm)
                meta = dict(model=name, density=den, seed=seed, lag=lag)
                vals = {}
                for radius in [0, 10, 50]:
                    if not radius:
                        err = e
                        scale = np.sqrt(var)
                    else:
                        k = d < radius
                        u, v = i[k], j[k]
                        err = e[:, :, u] - e[:, :, v]
                        f1, f2 = A[..., 8][:, :, u], A[..., 8][:, :, v]
                        r = (f1 * f1 + f2 * f2) / 2
                        cov = bcov[:, :, k].copy()
                        for m, ell in enumerate(ranges):
                            cov += (
                                A[..., m][:, :, u]
                                * A[..., m][:, :, v]
                                * (f1 * f2 / r)
                                * np.exp(-d[k, None] / (ell * np.sqrt(r)))
                            )
                        scale = np.sqrt(var[:, :, u] + var[:, :, v] - cov)
                    val = crps(err, scale)
                    assert np.array_equal(np.isfinite(val), np.isfinite(err))
                    vals[f"p{radius}"] = np.nanmean(val, (0, 1, 2))
                    vals[f"c{radius}"] = np.nanmean(
                        np.where(
                            np.isfinite(err), abs(err) <= 1.644854 * scale, np.nan
                        ),
                        (0, 1, 2),
                    )
                    if den == 0.2:
                        rep[name, radius].append(
                            (np.nansum(val, axis=0), np.isfinite(val).sum(0))
                        )
                        for label, mask in masks().items():
                            pick = mask if not radius else mask[u] & mask[v]
                            sub = val[:, :, pick]
                            n = int(np.isfinite(sub).any((0, 1, 3)).sum())
                            if n:
                                strata.append(
                                    dict(
                                        **meta,
                                        subset=label,
                                        radius=radius,
                                        n=n,
                                        score=np.nanmean(sub),
                                    )
                                )
                for h in range(7):
                    rows.append(dict(**meta, h=h, **{k: v[h] for k, v in vals.items()}))
                if den == 0.2:
                    for label, mask in masks().items():
                        for h in (0, 6):
                            a = A[:, :, mask, h, 5:9]
                            lens.append(
                                dict(
                                    **meta,
                                    subset=label,
                                    h=h,
                                    **dict(
                                        zip(
                                            ["Z", "T", "P", "factor"], a.mean((0, 1, 2))
                                        )
                                    ),
                                )
                            )
                print(seed, den, arm, flush=True)
    df = pd.DataFrame(rows)
    print(df.groupby(["density", "model"]).mean().round(5).to_string())
    df.to_csv(dest / f"{tag}.csv", index=False)
    pd.DataFrame(strata).to_csv(dest / f"{tag}_regions.csv", index=False)
    pd.DataFrame(lens).to_csv(dest / f"{tag}_length.csv", index=False)
    bootstrap(
        rep,
        [
            ("A" + str(m), "A" + str(n))
            for m, n in dict.fromkeys(
                [(m, 0) for m in arms if m] + list(zip(arms[1:], arms))
            )
        ],
        tag + "_ci.csv",
    )


if __name__ == "__main__" and "eval" in sys.argv:
    with threadpool_limits(2):
        evaluate(list(range(9)), [0.2, 0.1, 0.4], "screen")


if __name__ == "__main__" and "verify" in sys.argv:
    with threadpool_limits(2):
        evaluate([0, 9, 6, 10, 3], [0.2, 0.1, 0.4], "verify")
        for lag in (3, 6):
            evaluate([0, 6, 9, 10], [0.2], f"lag{lag}", lag)

if __name__ == "__main__" and "ablate" in sys.argv:
    with threadpool_limits(2):
        evaluate([0, 3, 11], [0.2], "permute")
        for lag in (3, 6):
            evaluate([0, 3], [0.2], f"check{lag}", lag)

if __name__ == "__main__" and "attribute" in sys.argv:
    with threadpool_limits(2):
        evaluate([0, 9, 10, 12, 13], [0.2], "attribute")

if __name__ == "__main__" and "matched" in sys.argv:
    with threadpool_limits(2):
        evaluate([0, 14, 10], [0.2, 0.1, 0.4], "matched")
