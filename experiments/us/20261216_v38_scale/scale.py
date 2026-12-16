"""Lead-dependent routing of lagged station innovations."""

import torch as t
from torch import nn
from model import Field, mlp, clocks, gather, links, normalize


class Router(Field):
    def __init__(self, arm, w=96):
        super().__init__(arm, w)
        for key in ("spatial", "qk", "sk", "sv", "local", "velocity", "out"):
            delattr(self, key)
        self.flow = True
        self.height = mlp(w, 32, 1)
        self.edge_k = mlp(5, 48, 64)
        self.node_k = nn.Linear(w, 64)
        self.route = mlp(w * 2 + 4, 128, 64)
        self.values = nn.Linear(w, w)
        self.init = mlp(2 * w + 8, 128, w)
        self.velocity = mlp(w, 48, 2)
        self.head = nn.Sequential(nn.LayerNorm(3 * w + 24), mlp(3 * w + 24, 192, 1))
        self.register_buffer("lags", t.tensor([1, 2, 3, 4, 6, 9, 12, 24]))
        self.register_buffer(
            "radii", t.tensor([15.0, 25.0, 40.0, 55.0, 75.0, 100.0, 140.0, 200.0])
        )

        if arm in ("mix", "globalmix"):
            self.mix = mlp(2 * w + 4, 64, 64)
            nn.init.zeros_(self.mix[-1].weight)
            nn.init.zeros_(self.mix[-1].bias)
            self.register_buffer("prior", t.eye(8) * 3)
        if arm == "nodeonly":
            self.value = ZeroMessage()

    def forward(self, x, g, q, active, issue, intervention=""):
        active = active & x.isfinite().any(-1)
        a, z, age = self.encode(x, g, active, issue, intervention)
        b, n = q.shape[:2]
        idx, edge, valid, xy = links(g, q, active, 64)
        # Each head sees one measured backward difference and its availability.
        old = x.index_select(2, 167 - self.lags)
        present = old.isfinite() & x[:, :, -1:].isfinite()
        dz = t.where(present, (x[:, :, -1:] - old) / 15, 0.0)
        if intervention == "nolag" or self.arm == "omit":
            dz = dz * 0
        s = self.height(a).sigmoid() * 3 + 1
        if self.arm == "height2":
            s = t.full_like(s, 2.0)
        lifted = (
            (45 * gather(z, idx) + 80)
            * t.exp((edge[..., 2] / gather(s, idx).squeeze(-1)).clamp(-1, 1))
            - 80
        ) / 45
        lag = gather(dz, idx).transpose(2, 3)
        seen = gather(present, idx).transpose(2, 3)
        stale = gather(age, idx).float().log1p()
        k = (
            (
                self.edge_k(t.cat([edge, stale[..., None]], -1))
                + gather(self.node_k(a), idx)
            )
            .reshape(b, n, 64, 8, 8)
            .permute(0, 1, 3, 2, 4)
        )
        value = gather(self.values(a), idx).reshape(b, n, 64, 8, -1).transpose(2, 3)

        def read(logits, shift):
            r2 = (xy[:, :, None] - shift[:, :, :, None]).square().sum(-1)
            score = (
                logits
                - 1.7 * t.log1p(r2[:, :, :, None] / self.radii[:, None].square())
                - 0.8 * stale[:, :, None, None]
            )
            w = normalize(score, valid[:, :, None, None])
            agg = (w.unsqueeze(-2) @ value[:, :, None]).squeeze(-2).flatten(-2)
            level = (w * lifted[:, :, None, None]).sum(-1)
            return (
                agg,
                level,
                (w * lag[:, :, None]).sum(-1),
                (w * seen[:, :, None]).sum(-1),
            )

        c = clocks(issue)
        query = self.geo(q) + self.time(c)[:, None]
        init, base, *_ = read(0.0, t.zeros_like(xy[:, :, :1]))
        state = self.init(t.cat([query, init.squeeze(2), base.squeeze(2)], -1))
        raw = self.velocity(state)
        v = 65 * raw / (1 + raw.square().sum(-1, keepdim=True)).sqrt()
        direction = (
            {"still": 0 * v, "flip": -v, "rotate": v @ self.rot}.get(intervention, v)
            if self.flow
            else v * 0
        )
        times = clocks(issue[:, None] + self.leads)
        token = self.lead(self.leads) + self.time(times)
        h = state[:, :, None].expand(-1, -1, 7, -1)
        tok = token[:, None].expand(-1, n, -1, -1)
        control = t.cat([h, tok, times[:, None].expand(-1, n, -1, -1)], -1)
        if self.arm == "fixed" or intervention == "static":
            control = control[:, :, :1].expand_as(control)
        r = self.route(control).reshape(b, n, 7, 8, 8)
        logits = t.einsum("bnthd,bnhkd->bnthk", r, k) / 8**0.5
        agg, level, trend, support = read(
            logits, -direction[:, :, None] * self.leads[None, None, :, None]
        )
        if self.arm in ("mix", "globalmix"):
            # Every spatial head can select any of eight history lengths.
            shift = -direction[:, :, None] * self.leads[None, None, :, None]
            r2 = (xy[:, :, None] - shift[:, :, :, None]).square().sum(-1)
            w = normalize(
                logits
                - 1.7 * t.log1p(r2[:, :, :, None] / self.radii[:, None].square())
                - 0.8 * stale[:, :, None, None],
                valid[:, :, None, None],
            )
            mix = self.mix(
                control if self.arm == "mix" else t.zeros_like(control)
            ).reshape(b, n, 7, 8, 8)
            prob = (mix + self.prior).softmax(-1)
            if intervention == "diagonal":
                prob = t.eye(8, device=x.device)

            def blend(data):
                return ((w @ data.transpose(2, 3)[:, :, None].float()) * prob).sum(-1)

            trend, support = blend(lag), blend(seen)
        pred = level.mean(-1) + self.head(
            t.cat([h, tok, agg, level, trend, support], -1)
        ).squeeze(-1)
        return pred, level.mean(-1), v


class ZeroMessage(nn.Module):
    def forward(self, x):
        return x[..., :32] * 0
