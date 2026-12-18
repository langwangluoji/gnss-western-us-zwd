"""Query a discrete set of characteristics. No physics term in the objective."""

from make import *
from torch import nn
import time

arms = ["local", "fixed", "twist", "uniform", "ray"]


def routes(mode):
    lead, angle, lag = np.indices((7, 9, 3))
    radius = lead + 3 * lag
    if mode == "local":
        radius *= 0
    if mode == "fixed":
        radius = lead
    rotate = {"twist": 2 * lag, "reverse": 4, "turn": -2 * lag}.get(mode, 0)
    direction = np.where(angle == 0, 0, 1 + (angle - 1 + rotate) % 8)
    return t.as_tensor((radius * 9 + direction) * 3 + lag, dtype=t.long)


class Query(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.register_buffer("route", routes(arm))
        self.register_buffer("directions", t.tensor(vel / 40, dtype=t.float32))
        self.register_buffer("lead", t.arange(7, dtype=t.float32) / 6)
        self.token = nn.Linear(7, 16)
        self.move = nn.Linear(16, 16, bias=False)
        self.query = nn.Sequential(nn.Linear(21, 24), nn.SiLU(), nn.Linear(24, 16))
        self.key = nn.Linear(16, 16)
        self.value = nn.Linear(16, 16)
        self.read = nn.Sequential(nn.Linear(37, 32), nn.SiLU(), nn.Linear(32, 2))
        nn.init.zeros_(self.read[-1].bias)

    def forward(self, grid, base, route=None, override=None):
        # [N,13,9,3,5]; insert hypothesized transport into the indices.
        n = len(grid)
        idx = self.route if route is None else route
        path = grid.reshape(n, -1, 5)[:, idx].float()
        direction = self.directions[None, None, :, None].expand(n, 7, 9, 3, 2)
        tokens = self.token(t.cat([path, direction], -1))
        h = t.tanh(tokens[:, :, :, 2])
        for i in (1, 0):
            h = t.tanh(tokens[:, :, :, i] + self.move(h))
        level = base[:, 0, :7]
        context = t.stack(
            [
                (level - 80) / 45,
                (level - level[:, :1]) / 15,
                base[:, 0, 7:14] / 15,
                self.lead.expand(n, -1),
                (level - base[:, 1, :7]) / 15,
                base[:, 1, 7:14] / 15,
            ],
            -1,
        )
        local = grid[:, 0, 0].float().reshape(n, 1, 15).expand(-1, 7, -1)
        x = t.cat([context, local], -1)
        q = self.query(x)
        logits = (q[:, :, None] * self.key(h)).sum(-1) / 4
        if self.arm == "uniform":
            logits = logits * 0
        if self.arm == "static":
            fixed = t.zeros_like(x[:1])
            fixed[..., 3] = self.lead
            direction_h = t.tanh(
                self.token(
                    t.cat([t.zeros_like(path[:1, :, :, 0]), direction[:1, :, :, 0]], -1)
                )
            )
            logits = (self.query(fixed)[:, :, None] * self.key(direction_h)).sum(-1) / 4
        att = logits.softmax(-1).expand(n, -1, -1)
        if override is not None:
            att = override.expand_as(att)
        msg = (att[..., None] * self.value(h)).sum(-2)
        mu, s = self.read(t.cat([x, msg], -1)).unbind(-1)
        return 10 * mu, base[:, 0, 7:14] * t.exp(0.5 * s.tanh()), att


def load(key, seed, fitting, grid_dir=out, table_dir=here):
    p = grid_dir / f"grid_{key}_{int(fitting)}.npy"
    assert (
        sha(p)
        == pd.read_csv(table_dir / "grids.csv").set_index("file").loc[p.name, "sha"]
    )
    with source(key, seed, fitting) as z:
        b = z["data"][:, :, :2, :14]
        e = z["errors"]
        assert np.isfinite(b).all() and np.all(b[..., 7:] > 0)
    return [
        t.from_numpy(np.ascontiguousarray(a.reshape(-1, *a.shape[2:]))).cuda()
        for a in (np.load(p), b, e)
    ]


def run():
    t.backends.cuda.matmul.allow_tf32 = True
    rows = []
    manifest = []
    for seed in (17, 42):
        g, x, y = [t.cat(batch) for batch in zip(*(load(k, seed, True) for k in keys))]
        ok = y.isfinite()
        assert len(y) == 216000
        y = y.nan_to_num()
        for arm in arms:
            t.manual_seed(seed)
            net = Query(arm).cuda()
            opt = t.optim.AdamW(
                net.parameters(), lr=0.003, weight_decay=0.01, fused=True
            )
            rng = t.Generator(device="cuda").manual_seed(seed)
            for epoch in range(8):
                start = time.monotonic()
                batch = []
                for j in t.randperm(len(g), generator=rng, device="cuda").split(1024):
                    mu, s, _ = net(g[j], x[j])
                    e = y[j] + mu
                    loss = (
                        (e.square() / 100 + 0.3 * (s.log() + 0.5 * (e / s).square()))
                        * ok[j]
                    ).sum() / ok[j].sum().clamp_min(1)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    t.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()
                    batch.append(loss.detach())
                score = t.stack(batch).mean().item()
                assert np.isfinite(score)
                rows.append([seed, arm, epoch + 1, score])
                print(
                    seed,
                    arm,
                    epoch + 1,
                    round(score, 5),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
            p = out / f"{arm}_{seed}.pt"
            t.save(net.state_dict(), p)
            manifest.append([arm, seed, sha(p)])
        del g, x, y
    pd.DataFrame(rows, columns=["seed", "arm", "epoch", "loss"]).to_csv(
        here / "training.csv", index=False
    )
    pd.DataFrame(manifest, columns=["arm", "seed", "sha"]).to_csv(
        here / "weights.csv", index=False
    )


if __name__ == "__main__":
    run()
