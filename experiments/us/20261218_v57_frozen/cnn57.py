from predict57 import *
from run import schedule
from torch import nn
import math

N = 26000


def inputs(x, g, q, mask):
    off = q[:, :, None, :3] - g[:, None, :, :3]
    dist = (off[..., :2] * 1000).square().sum(-1)
    w = mask[:, None] / (dist + 25)
    w = w / w.sum(-1, keepdim=True).clamp_min(1e-12)
    support = w @ x.isfinite().float()
    factor = (-off[..., 2] * 3000 / 2200).clamp(-1, 1).exp()
    level = ((w * factor) @ x.nan_to_num()) / support.clamp_min(1e-8)
    return level, support, (dist.masked_fill(~mask[:, None], 1e9).amin(-1).sqrt() / 100)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(3, 32, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(32, 32, 4, stride=4),
            nn.GELU(),
        )
        self.lstm = nn.LSTM(32, 48, batch_first=True)
        self.att = nn.Linear(48, 1)
        self.head = nn.Sequential(nn.Linear(101, 64), nn.GELU(), nn.Linear(64, 7))

    def forward(self, x, g, q, mask):
        z, m, d = inputs(x, g, q, mask)
        v = (z - 80) / 45
        u = t.stack([v, m, v - v[..., -1:]], -2).flatten(0, 1)
        h, _ = self.lstm(self.cnn(u).transpose(1, 2))
        pool = (h * self.att(h).softmax(1)).sum(1)
        f = t.cat([pool, h[:, -1]], 1).reshape(*q.shape[:2], 96)
        return v[..., -1:] + self.head(
            t.cat([f, q[..., :3], d[..., None], v[..., -1:]], -1)
        )


def train(seed):
    dest = cache / f"cnn_{seed}.pt"
    t.manual_seed(seed)
    model = CNN().cuda()
    if dest.exists():
        model.load_state_dict(t.load(dest, weights_only=True))
        return model
    plan = schedule(seed, N)
    batch = [v[0].clone() for v in plan]
    opt = t.optim.AdamW(model.parameters(), fused=True)
    lag = gpu(np.arange(-167, 1))
    leads = gpu(np.arange(7))

    def step():
        opt.zero_grad(set_to_none=True)
        ids, mask, q, i = batch
        pos = i[:, None, None] - int(hours[0])
        x = obs.z[(pos + lag).clamp_min(0), ids[:, :, None]].masked_fill(
            pos + lag < 0, float("nan")
        )
        target = (obs.z[pos + leads, q[:, :, None]] - 80) / 45
        p = model(x, obs.g[ids], obs.g[q], mask)
        loss = (
            (p - target.nan_to_num()).square() * target.isfinite()
        ).sum() / target.isfinite().sum().clamp_min(1)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2)
        return loss.detach()

    stream = t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        for _ in range(5):
            step()
    t.cuda.current_stream().wait_stream(stream)
    graph = t.cuda.CUDAGraph()
    with t.cuda.graph(graph):
        loss = step()
    for i in range(N):
        for dst, seq in zip(batch, plan):
            dst.copy_(seq[i])
        opt.param_groups[0]["lr"] = (
            0.001 * min(1, (i + 1) / 500) * (0.55 + 0.45 * math.cos(math.pi * i / N))
        )
        graph.replay()
        opt.step()
        if (i + 1) % 1000 == 0:
            print(seed, i + 1, float(loss), flush=True)
            assert t.isfinite(loss)
    t.save(model.state_dict(), dest)
    return model


@t.no_grad()
def replay(models):
    z = gpu(np.load(source / "train.npy", mmap_mode="r")[:, :, 0].copy()).float()
    q = gpu(geom["test"]).float()
    for k, ids in sorted(ev.layouts.items()):
        assert set(ids) <= set(sp["fit"])
        idx = gpu(ids)
        result = {}
        for h in gpu(orig).split(6):
            x = z[
                h[:, None, None] - int(hours[0]) + gpu(np.arange(-167, 1)), idx[:, None]
            ]
            args = (
                x,
                obs.g[idx].expand(6, -1, -1),
                q.expand(6, -1, -1),
                t.ones_like(x[..., 0], dtype=t.bool),
            )
            level, support, _ = inputs(*args)
            assert (support[..., -1] > 0).all()
            result.setdefault("idw", []).append(level[..., -1:].expand(-1, -1, 7))
            if k.endswith(".2"):
                for seed, net in models.items():
                    result.setdefault(f"cnn_{seed}", []).append(net(*args) * 45 + 80)
        for tag, v in result.items():
            p = t.cat(v).cpu().numpy()
            assert np.isfinite(p).all()
            np.savez(cache / f"{tag}_{k}.npz", p=p, orig=orig)


if __name__ == "__main__":
    replay({s: train(s).eval() for s in (17, 42)})
