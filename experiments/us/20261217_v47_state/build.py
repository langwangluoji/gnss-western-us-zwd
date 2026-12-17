"""Cache causal features. No target observation enters a predictor."""

import sys, time, hashlib, json
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "20261216_v44_density"))
from density import tr, t, np, sp, extra, root, groups, orig, gpu, hours
from observations import g, d, z, gd, read_history, future
from dynamics import temporal
import pandas as pd

out = root / "v47_state_final"
out.mkdir(exist_ok=True)
layouts = {**sp["layouts"], **extra}
names = sorted(layouts)
cal = np.array(sp["calibration"])
assert len(cal) == 120 and not set(groups[cal]) & set(groups[sp["fit"]])
assert min(orig) >= 429528 and max(orig) + 6 < 438288


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def conditional(f, u, y, b):
    # standardized residual y; factor loadings f at references, u at queries.
    # b masks missing arrivals; diagonal includes idiosyncratic noise.
    w = b / (1 - f.square().sum(-1)).clamp_min(0.09)
    ft = f.transpose(1, 2) * w[:, None]
    a = ft @ f + t.eye(f.shape[-1], device=f.device)
    post = t.linalg.solve(a, ft @ y.nan_to_num()[..., None])
    gain = (u @ post).squeeze(-1)
    reduction = (u * (u - t.linalg.solve(a, u.transpose(1, 2)).transpose(1, 2))).sum(-1)
    return gain, reduction


@t.no_grad()
def produce(net, seed, key, stage):
    path = out / f"{stage}_{seed}_{key}.npz"
    if path.exists():
        return
    j = names.index(key)
    fit = stage == "fit"
    if fit:
        ends = np.linspace(hours[0] + 450, 429520, 150, dtype=int)[j::15]
        length = 72
    elif stage == "dev":
        ends = orig
        length = 24
    else:
        ends = orig[6::15]
        length = 168
    # Include the hour needed to generate the first prior.
    ts = ends[:, None] + np.arange(-length, 1)
    assert ts.max() + 6 < (429528 if fit else 438288)
    assert ts.min() >= hours[335]
    ids = gpu(layouts[key])
    assert set(layouts[key]) <= set(sp["fit"])
    q = g[cal] if fit else d
    n = len(q)
    geom = t.cat([q, g[ids]])
    dist = t.cdist(q[:, :2], g[ids, :2]) * 1000
    near, ix = dist.topk(16, largest=False)
    dh = (g[ids[ix], 2] - q[:, None, 2]) * 3
    cache = []
    for h in gpu(ts.ravel()).split(6 if len(ids) < 400 else 4):
        x = read_history(h[:, None, None] - int(hours[0]), ids[:, None])
        mu, _, (s, r, f) = net(
            x,
            g[ids].expand(len(h), -1, -1),
            geom.expand(len(h), -1, -1),
            t.ones_like(x[..., 0], dtype=t.bool),
            h,
            x.new_full((len(h), len(geom), 168), float("nan")),
        )
        mu = mu * 45 + 80
        cache.append(t.cat([mu, s, f[:, :, 1], temporal(r, f, 6)], -1).cpu())
    a = t.cat(cache).reshape(len(ends), length + 1, len(geom), -1)
    if not fit:
        # Reproduce the archived 223-query, batch-six geometry at scored origins.
        target = []
        for h in gpu(ends).split(6):
            x = read_history(h[:, None, None] - int(hours[0]), ids[:, None])
            mu, _, (s, r, f) = net(
                x,
                g[ids].expand(len(h), -1, -1),
                q.expand(len(h), -1, -1),
                t.ones_like(x[..., 0], dtype=t.bool),
                h,
                x.new_full((len(h), n, 168), float("nan")),
            )
            target.append(
                t.cat([mu * 45 + 80, s, f[:, :, 1], temporal(r, f, 6)], -1).cpu()
            )
        exact = t.cat(target)
        delta = (exact[..., :7] - a[:, -1, :n, :7]).abs()
        print(
            "query roundoff max/mean",
            delta.max().item(),
            delta.mean().item(),
            flush=True,
        )
        assert delta.mean() < 0.005 and delta.max() < 0.25
        a[:, -1, :n] = exact
    pieces = []
    for index in range(0, len(ends), 4):
        v = a[index : index + 4].cuda()
        old = v[:, :-1].flatten(0, 1)
        now = v[:, 1:, :n].flatten(0, 1)
        h = gpu(ts[index : index + 4, 1:].ravel())
        arrival = z[(h[:, None] - int(hours[0])), ids]
        err = arrival - old[:, n:, 1]
        valid = err.isfinite()
        prior = old[:, :n, 1]
        sigma = old[:, :n, 8]
        gain, reduction = conditional(
            old[:, n:, 14:-1], old[:, :n, 14:-1], err / old[:, n:, 8], valid
        )
        scaled = err[:, ix].nan_to_num() * t.exp((dh / 2).clamp(-1, 1))
        avail = valid[:, ix]
        feats = []
        for km in (30, 120):
            w = t.exp(-near / km - dh.abs() / 1.5) * avail
            w = w / w.sum(-1, keepdim=True).clamp_min(1e-8)
            feats.extend([(w * scaled).sum(-1), (w * scaled.abs()).sum(-1)])
        static = t.stack(
            [q[:, 2], q[:, -1], near[:, 0] / 100, dh[:, 0], near.mean(-1) / 200], -1
        ).expand(len(h), -1, -1)
        record = t.cat(
            [
                now[:, :, :14],
                now[:, :, -1:],
                prior[..., None],
                sigma[..., None],
                t.stack(feats + [avail.float().mean(-1), gain * sigma, reduction], -1),
                static,
            ],
            -1,
        )
        assert t.isfinite(record).all() and record.shape[-1] == 29
        pieces.append(record.reshape(len(v), length, n, -1).cpu().numpy())
    x = np.concatenate(pieces)
    # Labels are materialized only after every forecast has been computed.
    y = (
        (z[:, cal] if fit else gd)[gpu(ts[:, 1:, None] - hours[0] + np.arange(7))]
        .transpose(-1, -2)
        .cpu()
        .numpy()
    )
    if not fit:
        ref = root / (
            f"v40_evolution/blind_{seed}"
            if key in sp["layouts"]
            else f"v44_density/original_blind_{seed}"
        )
        e = np.load(ref / "errors.npz")
        base = e["errors"][list(e["layouts"]).index(key)]
        if stage == "stress":
            base = base[6::15]
        np.testing.assert_allclose(x[:, -1, :, :7] - y[:, -1], base, atol=0.002, rtol=0)
    temp = path.with_suffix(".tmp.npz")
    np.savez(temp, x=x, y=y, ends=ends)
    temp.replace(path)
    print(time.ctime(), path.name, x.shape, flush=True)


if __name__ == "__main__":
    mark = out / "build.sha"
    if mark.exists():
        assert mark.read_text() == sha(Path(__file__))
    mark.write_text(sha(Path(__file__)))
    meta = pd.read_csv(here.parent / "20261216_v40_evolution/runs.csv")
    for stage in ("fit", "dev", "stress"):
        for seed in (17, 42):
            p = root / f"v40_evolution/blind_{seed}/final.pt"
            assert (
                sha(p)
                == meta[(meta.arm == "blind") & (meta.seed == seed)].final_sha256.item()
            )
            net = tr.Memory("blind").cuda().eval()
            net.load_state_dict(t.load(p, weights_only=True, map_location="cpu"))
            for key in names:
                if stage != "stress" or key.endswith("0.2"):
                    produce(net, seed, key, stage)
