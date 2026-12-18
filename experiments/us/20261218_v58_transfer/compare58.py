"""Inductive graph baselines and patch Transformer with shared v5.7 optimizer."""

import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "20261218_v57_frozen"))
import cnn57 as bench
from cnn57 import t, nn, np, gpu, inputs, ev, geom, source, root, sp, orig, obs, hours

cache = root / "v58_transfer"


class Patch(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(36, 48)
        self.pos = nn.Parameter(0.02 * t.randn(1, 14, 48))
        self.blocks = nn.Sequential(
            *[
                nn.TransformerEncoderLayer(
                    48, 4, 96, dropout=0, batch_first=True, norm_first=True
                )
                for _ in range(2)
            ]
        )
        self.out = nn.Sequential(
            nn.LayerNorm(101), nn.Linear(101, 64), nn.GELU(), nn.Linear(64, 7)
        )

    def forward(self, x, g, q, m):
        z, ok, d = inputs(x, g, q, m)
        z = (z - 80) / 45
        seq = t.stack([z, ok, z - z[..., -1:]], -1).reshape(-1, 14, 36)
        v = self.blocks(self.embed(seq) + self.pos)
        f = t.cat([v[:, -1], v.mean(1)], -1).reshape(*q.shape[:2], 96)
        return z[..., -1:] + self.out(
            t.cat([f, q[..., :3], d[..., None], z[..., -1:]], -1)
        )


class Graph(nn.Module):
    def __init__(self, wave):
        super().__init__()
        self.wave = wave
        self.project = nn.Conv1d(2, 16, 12, 12)
        if wave:
            self.key = nn.Linear(8, 12)
            self.query = nn.Linear(8, 12)
        self.filters = nn.ModuleList(
            [
                nn.Conv1d(16, 32, 2, dilation=d)
                for d in ([1, 2, 4, 6] if wave else [3, 3, 3, 4])
            ]
        )
        self.mix = nn.ModuleList(
            [nn.Linear(48 if wave else 32, 16) for _ in self.filters]
        )
        self.out = nn.Sequential(
            nn.Linear(16 * 4 + 10, 64), nn.GELU(), nn.Linear(64, 7)
        )

    def forward(self, x, g, q, m):
        b, n, _ = x.shape
        z, _, d = inputs(x, g, q, m)
        last = (z[..., -1:] - 80) / 45
        v = t.stack([((x - 80) / 45).nan_to_num(), x.isfinite().float()], 2)
        h = self.project(v.flatten(0, 1))

        def weights(a, scale):
            dist = (a[:, :, None, :2] - g[:, None, :, :2]).square().sum(-1)
            return (-dist / scale**2).masked_fill(~m[:, None], -1e8).softmax(-1)

        adj = weights(g, 0.10)
        if self.wave:
            adapt = (
                (self.query(g) @ self.key(g).transpose(1, 2))
                .relu()
                .masked_fill(~m[:, None], -1e8)
                .softmax(-1)
            )
        skips = []
        for conv, layer in zip(self.filters, self.mix):
            u, v = conv(h).chunk(2, dim=1)
            msg = (u.tanh() * v.sigmoid()).reshape(b, n, 16, -1)

            def diffuse(A):
                return (A @ msg.flatten(2)).reshape_as(msg)

            channels = [msg, diffuse(adj)]
            if self.wave:
                channels.append(diffuse(adapt))
            h = h[..., -u.size(-1) :] + layer(
                t.cat(channels, 2).transpose(2, 3)
            ).transpose(2, 3).flatten(0, 1)
            skips.append(h[..., -1].reshape(b, n, 16))
        context = weights(q, 0.065) @ t.cat(skips, -1)
        return last + self.out(t.cat([context, q, last, d[..., None]], -1))


@t.no_grad()
def eval_model(net, tag):
    z = gpu(np.load(source / "train.npy", mmap_mode="r")[:, :, 0].copy()).float()
    q = gpu(geom["test"]).float()
    for k, ids in sorted(ev.layouts.items()):
        if not k.endswith(".2"):
            continue
        assert set(ids) <= set(sp["fit"])
        idx = gpu(ids)
        result = []
        for h in gpu(orig).split(6):
            x = z[
                h[:, None, None] - int(hours[0]) + gpu(np.arange(-167, 1)), idx[:, None]
            ]
            p = net(
                x,
                obs.g[idx].expand(6, -1, -1),
                q.expand(6, -1, -1),
                t.ones_like(x[..., 0], dtype=t.bool),
            )
            result.append(p * 45 + 80)
        p = t.cat(result).cpu().numpy()
        assert p.shape == (366, 222, 7) and np.isfinite(p).all()
        np.save(cache / f"{tag}_{k}.npy", p)


if __name__ == "__main__":
    for arm in ("patch", "stgcn", "wave"):
        bench.CNN = Patch if arm == "patch" else lambda: Graph(arm == "wave")
        bench.cache = cache / arm
        bench.cache.mkdir(exist_ok=True)
        for seed in [17, 42]:
            print(arm, seed, flush=True)
            if "--check" in sys.argv:
                bench.N = 3
                bench.cache = cache / ("probe_" + arm)
                bench.cache.mkdir(exist_ok=True)
            net = bench.train(seed).eval()
            if "--check" in sys.argv:
                break
            eval_model(net, f"{arm}_{seed}")
            del net
            t.cuda.empty_cache()
