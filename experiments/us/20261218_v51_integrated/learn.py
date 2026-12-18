"""Joint mean and marginal scale calibration with a transport penalty on corrections."""

from records import *
import torch as t
from torch import nn

t.set_num_threads(3)
arms = ["direct_cal", "constant", "no_geo", "gate", "still", "reverse", "flow"]
directions = {"still": 0, "reverse": -1, "flow": 1}


class Gate(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.head = nn.Sequential(
            nn.Linear(17, 24), nn.SiLU(), nn.Linear(24, 12), nn.SiLU(), nn.Linear(12, 2)
        )

    def forward(self, x, delta, local):
        # Only reference-dependent features and differences, never the common residual.
        if self.arm == "no_geo":
            x = t.cat([x[..., :8], t.zeros_like(x[..., 8:])], -1)
        a, b = self.head(x.clamp(-5, 5)).unbind(-1)
        w = a.sigmoid()
        if self.arm == "constant":
            w = t.full_like(w, 0.5)
        if self.arm == "direct_cal":
            w = t.ones_like(w)
        sd = x[..., 2] * 15 * t.exp(0.7 * b.tanh())
        return w * delta + (1 - w) * local, sd, w


def transport(vel, mask, direction):
    q = t.tensor(geometry(geo["train"][cal]), dtype=t.float32)
    # x_i - v * 3 h, 100 km horizontal and 1200 m height scales
    base = (
        t.cdist(q / t.tensor([100, 100, 1200]), q / t.tensor([100, 100, 1200])) ** 2
    ) * (-0.5)
    proj = (vel @ q[:, :2].T) * (-3 * direction / 10000)
    score = base[None] + proj[:, None, :]
    return score.masked_fill(~mask[:, None, :], -1e6).softmax(-1)


def run():
    z = list(records(True))
    x, y, vel = [
        t.from_numpy(np.concatenate([r[i] for r in z])).float() for i in [1, 2, 3]
    ]
    mask = y[..., 2].isfinite()
    keep = mask[..., 0].any(-1) & mask[..., 3].any(-1)
    print(int(keep.sum()), len(keep), flush=True)
    x, y, vel, mask = [a[keep] for a in (x, y, vel, mask)]
    y = y.nan_to_num()
    trace = []
    for seed in (17, 42):
        for arm in arms:
            t.manual_seed(seed)
            model = Gate(arm)
            opt = t.optim.AdamW(model.parameters(), lr=0.006, weight_decay=0.01)
            rng = t.Generator().manual_seed(seed)
            for epoch in range(14):
                log = []
                for ix in t.randperm(len(x), generator=rng).split(24):
                    d, l, p = y[ix].unbind(-1)
                    mu, sd, w = model(x[ix], d, l)
                    err = p + mu
                    ok = mask[ix]
                    nll = sd.log() + 0.5 * (err / sd).square()
                    obj = (((err / 10).square() + 0.4 * nll) * ok).sum() / ok.sum()
                    penalty = 0.0
                    if arm in directions:
                        M = transport(vel[ix], ok[:, :, 0], directions[arm])
                        adv = (M @ mu[:, :, 0, None]).squeeze(-1)
                        penalty = (
                            ((mu[:, :, 3] - adv) / 10).square() * ok[:, :, 3]
                        ).sum() / ok[:, :, 3].sum()
                        obj = obj + 0.15 * penalty
                    opt.zero_grad()
                    obj.backward()
                    opt.step()
                    log.append(
                        [
                            obj.item(),
                            float(penalty.detach()) if arm in directions else 0.0,
                            w.mean().item(),
                        ]
                    )
                trace.append([seed, arm, epoch + 1, *np.mean(log, 0)])
            dest = out / f"{arm}_{seed}.pt"
            t.save(model.state_dict(), dest)
            print(seed, arm, trace[-1][3:], flush=True)
    df = pd.DataFrame(
        trace, columns="seed arm epoch loss penalty direct_weight".split()
    )
    assert np.isfinite(df.loss).all()
    df.to_csv(here / "training.csv", index=False)
    pd.DataFrame(
        [[a, s, sha(out / f"{a}_{s}.pt")] for a in arms for s in (17, 42)],
        columns=["arm", "seed", "sha"],
    ).to_csv(here / "weights.csv", index=False)


if __name__ == "__main__":
    run()
