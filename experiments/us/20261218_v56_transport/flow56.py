from pathlib import Path
import sys

here = Path(__file__).resolve().parent
old = here.parent / "20261218_v53_eulag"
sys.path.insert(0, str(old))
import eulag as base
from eulag import (
    t,
    nn,
    np,
    pd,
    root,
    sp,
    extra,
    gpu,
    obs,
    tr,
    sha,
    math,
    time,
    json,
    hashlib,
    orig,
    hours,
    groups,
    joint,
    mlp,
)

out = root / "v56_transport"
out.mkdir(exist_ok=True)
arms = ("control", "static", "mobile")
steps = 11000


def plan(seed):
    return [a[29000:].clone() for a in tr.schedule(seed, 29000 + steps)]


class Transport(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.sign = 1.0 if arm == "mobile" else 0.0
        self.flow = mlp(11, 32, 4)
        self.mix = mlp(12, 32, 18)
        nn.init.zeros_(self.mix[-1].weight)
        nn.init.zeros_(self.mix[-1].bias)
        self.register_buffer("lead", t.arange(7).float(), persistent=False)

    def forward(self, x, g, q, active, ref, z, mu, par):
        s, r, f = par
        valid = active & x[..., -1].isfinite() & x[..., -169:-1].isfinite().any(-1)
        idx, edge, allow, _ = joint.links(g, q, valid, 16)

        def take(a):
            return joint.gather(a, idx)

        dx = (take(g[..., 0]) - q[..., 0, None]) * 1000
        dy = (take(g[..., 1]) - q[..., 1, None]) * 1000
        dz = edge[..., 2].abs()
        u = take((x[..., -1].nan_to_num() - 80) / 45 - ref)
        delta = take(((x[..., -1] - x[..., -4]) / 45).nan_to_num())
        dist2 = dx.square() + dy.square()
        a = joint.normalize(-dist2 / 8450 - dz, allow)
        avg = lambda v: (a * v).sum(-1)
        topo = t.stack(
            [
                avg(u),
                avg(delta),
                avg(delta * dx / 65),
                avg(delta * dy / 65),
                avg(dz),
                avg(dist2) / 1e4,
                mu[..., 0],
                s[..., 0] / 20,
            ],
            -1,
        )
        h = self.flow(t.cat([topo, q[..., 2:5]], -1))
        v = h[..., :2]
        v = 50 * v / (1 + v.square().sum(-1, keepdim=True)).sqrt()
        L = 30 + 100 * h[..., 2].sigmoid()
        tau = 1 + 11 * h[..., 3].sigmoid()
        shift = v[..., None, :] * self.lead[:, None] * self.sign
        self.displacement = shift[..., 6, :].detach().norm(dim=-1)
        cost = (
            (dx[..., None, :] + shift[..., 0, None]).square()
            + (dy[..., None, :] + shift[..., 1, None]).square()
        ) / (2 * L[..., None, None].square())
        w = joint.normalize(-cost - dz[..., None, :], allow[..., None, :])
        fr = z[..., 2:]
        fr = fr * (0.9 / (1 + fr.square().sum(-1, keepdim=True))).sqrt()
        sd = (2 + 38 * z[..., 1].sigmoid()) / 20
        # Variance of a weighted innovation under diagonal plus low rank covariance.
        wf = w * take(sd)[..., None, :]
        diag = (wf.square() * take(1 - fr.square().sum(-1))[..., None, :]).sum(-1)
        shared = (wf @ t.stack([take(j) for j in fr.unbind(-1)], -1)).square().sum(-1)
        decay = (-self.lead / tau[..., None]).exp()
        prop = lambda val: (w * val[..., None, :]).sum(-1) * decay
        features = t.stack(
            [
                mu,
                s / 20,
                prop(u),
                prop(delta),
                prop(u.square()),
                (diag + shared) * decay.square(),
                1 - decay,
                decay,
                L[..., None].expand_as(s) / 100,
                q[..., 2, None].expand_as(s),
                prop(dz),
                self.lead.expand_as(s) / 6,
            ],
            -1,
        )
        y = self.mix(features).tanh()
        f = f + 0.06 * y[..., 2:]
        f = f / (f.square().sum(-1, keepdim=True) / 0.9).clamp_min(1).sqrt()
        return mu + 0.12 * y[..., 0], (s * (0.2 * y[..., 1]).exp(), r, f)


class Model(base.Model):
    def __init__(self, arm, seed):
        super().__init__("continue", seed)
        path = base.out / f"continue_{seed}" / "final.pt"
        assert (
            sha(path)
            == pd.read_csv(old / "manifest.csv")
            .set_index(["arm", "seed"])
            .loc[("continue", seed), "weights"]
        )
        self.load_state_dict(t.load(path, weights_only=True, map_location="cpu"))
        if arm != "control":
            self.exchange = Transport(arm)
            self.prior_head.register_forward_hook(self.capture_prior56)

    def capture_prior56(self, module, args, y):
        self.z = y

    def forward(self, x, g, q, active, issue, *args):
        mu, level, par = super().forward(x, g, q, active, issue, *args)
        if hasattr(self, "exchange"):
            mu, par = self.exchange(x, g, q, active, self.prior[1], self.z, mu, par)
        return mu, level, par
