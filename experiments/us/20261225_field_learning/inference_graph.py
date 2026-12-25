"""Loss-free forward graphs using the original trained layers.

These paths never replace the predictions in the registered comparisons.
Use for checking algebra and profiling the cost of a point plus its Gaussian
parameters. All inputs must satisfy the reference-only contract.
"""

import math

import torch as t
from torch import nn

from inductive import net


class PairedField(nn.Module):
    """Fold the two source histories into the batch and omit empty query tokens."""

    def __init__(self, model):
        super().__init__()
        assert model.kind == "joint" and model.mode == "blind" and model.arm == "omit"
        assert getattr(model, "variant_id", "111") == "111"
        self.arm = "omit"
        for name in (
            "geo long frame key query edge value cell post node time lead "
            "height edge_k node_k route values init fuse prior_head inject correction update"
        ).split():
            setattr(self, name, getattr(model, name))
        self.velocity = nn.Sequential(*model.velocity.children())
        self.mean = model.head.mean
        self.params = model.head.params
        for key in ["bin_end", "leads", "radii", "lags", "eye16"]:
            self.register_buffer(key, getattr(model, key))
        # Mean, population SD and availability returned by window() for all-NaN histories.
        stats = self.radii.new_zeros(1, 12)
        stats[:, 4:8] = math.sqrt(1.0e-5)
        with t.no_grad():
            # A fresh Sequential bypasses the parent hook that projects zero target tokens.
            h = nn.Sequential(*model.selfnet.children())(stats)
            self.register_buffer("constant", h.reshape(1, 1, 1, 32).detach().clone())

    def states(self, x, g, active, hour):
        ok = active & x[..., -168:].isfinite().any(-1)
        self.long.inputs = x, g, ok, hour
        self.long.own = x[:, :0], g[:, :0]
        a, latest, age = net.Field.encode(self, x[..., -168:], g, ok, hour, "")
        return a, latest, age, ok

    def decode(self, x, g, q, active, hour, a, z, age):
        b, n = q.shape[:2]
        idx, edge, valid, xy = net.links(g, q, active, 64)
        seen = x.index_select(2, 167 - self.lags).isfinite() & x[..., -1:].isfinite()
        seen = net.gather(seen, idx).transpose(2, 3)
        H = 1 + 3 * self.height(a).sigmoid()
        lifted = (
            (45 * net.gather(z, idx) + 80)
            * t.exp((edge[..., 2] / net.gather(H, idx).squeeze(-1)).clamp(-1, 1))
            - 80
        ) / 45
        stale = net.gather(age, idx).float().log1p()
        value = net.gather(self.values(a), idx).reshape(b, n, 64, 8, 12).transpose(2, 3)
        keys = (
            (
                self.edge_k(t.cat([edge, stale[..., None]], -1))
                + net.gather(self.node_k(a), idx)
            )
            .reshape(b, n, 64, 8, 8)
            .permute(0, 1, 3, 2, 4)
        )

        def read(logits, shift):
            d2 = (xy[:, :, None] - shift[:, :, :, None]).square().sum(-1)
            score = (
                logits
                - 1.7 * t.log1p(d2[:, :, :, None] / self.radii[:, None].square())
                - 0.8 * stale[:, :, None, None]
            )
            w = net.normalize(score, valid[:, :, None, None])
            message = (w.unsqueeze(-2) @ value[:, :, None]).squeeze(-2).flatten(-2)
            level = (w * lifted[:, :, None, None]).sum(-1)
            return message, level, w

        first, base, _ = read(0.0, t.zeros_like(xy[:, :, :1]))
        query = self.geo(q) + self.time(net.clocks(hour))[:, None]
        state = self.init(t.cat([query, first.squeeze(2), base.squeeze(2)], -1))
        u = self.velocity(state)
        v = 65 * u / (1 + u.square().sum(-1, keepdim=True)).sqrt()
        clock = net.clocks(hour[:, None] + self.leads)
        token = self.lead(self.leads) + self.time(clock)
        h = state[:, :, None].expand(-1, -1, 7, -1)
        tok = token[:, None].expand(-1, n, -1, -1)
        control = t.cat([h, tok, clock[:, None].expand(-1, n, -1, -1)], -1)
        route = self.route(control).reshape(b, n, 7, 8, 8)
        logits = t.einsum("bnthd,bnhkd->bnthk", route, keys) / math.sqrt(8)
        agg, level, w = read(logits, -v[:, :, None] * self.leads[None, None, :, None])
        support = (w * seen[:, :, None]).sum(-1)
        ctx = t.cat([h, tok, agg, level, t.zeros_like(level), support], -1)
        field = level.mean(-1) + self.mean(ctx).squeeze(-1)
        zero = t.zeros_like(field)
        controls = t.stack([zero, zero, field, zero], -1)
        residual = self.fuse(
            t.cat([ctx, self.constant.expand(b, n, 7, 32), controls], -1)
        )
        y = field + 0.2 * residual[..., 1]
        raw = self.params(ctx) + residual[..., 3:]
        sd = 1 + 39 * raw[..., 0].sigmoid()
        r = 0.97 * raw[..., 1].sigmoid()
        f = raw[..., 2:]
        f = f * (0.9 / (1 + f.square().sum(-1, keepdim=True))).sqrt()
        return y, sd, r, f, ctx

    def forward(self, x, g, q, active, hour):
        assert x.shape[-1] == 337
        both = t.cat([x[..., :-1], x[..., 1:]])
        gg = t.cat([g, g])
        times = t.cat([hour - 1, hour])
        a, last, age, ok = self.states(both, gg, t.cat([active, active]), times)
        prev, now = a.chunk(2)
        prior = self.prior_head(prev)
        estimate = last.chunk(2)[0] + 0.25 * prior[..., 0]
        sd = 2 + 38 * prior[..., 1].sigmoid()
        fr = prior[..., 2:]
        fr = fr * (0.9 / (1 + fr.square().sum(-1, keepdim=True))).sqrt()
        valid = active & x[..., -1].isfinite() & x[..., -169:-1].isfinite().any(-1)
        error = ((x[..., -1].nan_to_num() - 80) / 45 - estimate) * valid
        z = 45 * error / sd
        report = t.stack([error, z.clamp(-6, 6), sd / 20, valid.float()], -1)
        now = now + 0.2 * self.inject(t.cat([prev, report], -1)) * valid[..., None]
        y, s, r, f, ctx = self.decode(
            both[..., -168:],
            gg,
            t.cat([q, q]),
            ok,
            times,
            t.cat([prev, now]),
            last,
            age,
        )
        before, mu = y.chunk(2)
        u, s = s.chunk(2)
        f0, f = f.chunk(2)
        r = r.chunk(2)[1]
        idx, edge, allow, xy = net.links(g, q, valid, 16)
        w = net.normalize(-xy.norm(dim=-1) / 50 - edge[..., 2].abs(), allow)
        local = (
            w * net.gather(error, idx) * t.exp((0.5 * edge[..., 2]).clamp(-1, 1))
        ).sum(-1)
        weight = valid / (1 - fr.square().sum(-1)).clamp_min(0.09)
        ft = fr.transpose(1, 2) * weight[:, None]
        M = self.eye16 + ft @ fr
        inverse = self.eye16 / M.norm(dim=(-1, -2), keepdim=True)
        for _ in range(13):
            inverse = inverse @ (2 * self.eye16 - M @ inverse)
        fq = f0[:, :, 1]
        gain = (fq @ (inverse @ (ft @ z[..., None]))).squeeze(-1) * u[:, :, 1] / 45
        reduction = ((fq - fq @ inverse) * fq).sum(-1)
        delta = t.cat([before[..., 1:] - mu[..., :6], t.zeros_like(mu[..., :1])], -1)
        features = t.stack(
            [
                delta,
                s / 20,
                local[..., None].expand_as(s),
                gain[..., None].expand_as(s),
                reduction[..., None].expand_as(s),
                allow.float().mean(-1, keepdim=True).expand_as(s),
            ],
            -1,
        )
        geo = q[..., 2:6][:, :, None].expand(-1, -1, 7, -1)
        updated = self.update(
            t.cat([features, geo, self.correction(ctx.chunk(2)[1])], -1)
        )
        mu = (
            mu + 0.35 * updated[..., 0].sigmoid() * delta + 0.2 * updated[..., 1].tanh()
        )
        s = s * t.exp(0.25 * updated[..., 2].tanh())
        f = f + 0.08 * updated[..., 3:].tanh()
        f = f / (f.square().sum(-1, keepdim=True) / 0.9).clamp_min(1).sqrt()
        return mu, None, (s, r, f)


class CurrentAttention(nn.Module):
    """The previous-hour encoder contributes only to the auxiliary training term."""

    def __init__(self, model):
        super().__init__()
        for name in ["time", "source", "lead", "query", "layers", "out"]:
            setattr(self, name, getattr(model, name))
        self.register_buffer("leads", model.leads)

    def forward(self, x, g, q, active, hour):
        h, latest, age, valid = net.AttentionField.encode(
            self, x[..., 1:], g, active, hour
        )
        edges = net.neighbourhood(g, q, valid, age, 64)
        idx, allowed, attrs, d2 = edges
        adjusted = (
            net.take(latest, idx) * t.exp((attrs[..., 2] / 2.2).clamp(-1, 1)) - 80
        ) / 45
        weights = net.norm(-(d2 + 25).log() - 0.8 * attrs[..., 4], allowed)
        baseline = (weights * adjusted).sum(-1, keepdim=True)
        support = (weights * attrs[..., 3]).sum(-1, keepdim=True)
        stat = t.cat([q, baseline, support], -1)[:, :, None].expand(-1, -1, 7, -1)
        time = net.clock(hour[:, None] + self.leads)[:, None].expand(
            -1, q.size(1), -1, -1
        )
        v = self.query(t.cat([stat, time], -1)) + self.lead(self.leads)
        for block in self.layers:
            v = block(h, v, edges, adjusted)
        raw = self.out(v)
        factors = raw[..., 3:]
        factors = factors * (0.9 / (1 + factors.square().sum(-1, keepdim=True))).sqrt()
        return (
            baseline + raw[..., 0],
            None,
            (1 + 39 * raw[..., 1].sigmoid(), 0.97 * raw[..., 2].sigmoid(), factors),
        )
