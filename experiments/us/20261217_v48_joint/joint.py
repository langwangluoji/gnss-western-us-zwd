"""End-to-end shared two-issue predictor without target observations."""

import sys, time, hashlib, json
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "20261216_v44_density"))
import density as ds
from density import tr, t, np, root, sp, extra, ev, gpu
import observations as obs

sys.path.insert(0, str(here.parent / "20261216_v45_temporal"))
from encoders import Candidate, nn, mlp
from model import links, gather, normalize

out = root / "v48_joint"
out.mkdir(exist_ok=True)
arms = ["temporal", "aux", "graph", "joint"]
obs.past336 = gpu(np.arange(-336, 1))


def blank(array, pos, ids):
    return array.new_full(
        (*t.broadcast_shapes(pos.shape, ids.shape)[:-1], 168), float("nan")
    )


# Rebind the evaluation readers, so no target history is even gathered.
obs.station_history = blank
ev.station_history = blank


class Model(Candidate):
    def __init__(self, arm):
        super().__init__("adaptive")
        self.mode = "blind"
        self.kind = arm
        self.prior_head = nn.Sequential(nn.LayerNorm(96), mlp(96, 64, 18))
        self.inject = mlp(100, 64, 96)
        self.correction = nn.Sequential(nn.LayerNorm(312), mlp(312, 48, 16))
        self.update = mlp(26, 48, 19)
        self.register_buffer("eye16", t.eye(16))
        self.node_update = None

    def encode(self, *args):
        h, last, age = super().encode(*args)
        self.ref_hidden = h
        self.ref_last = last
        if self.node_update is not None:
            h = h + self.node_update
        return h, last, age

    def predict(self, x, g, q, active, i):
        return super().forward(
            x, g, q, active, i, x.new_full((*q.shape[:2], 336), float("nan"))
        )

    def forward(self, x, g, q, active, issue, own=None, intervention=""):
        assert x.shape[-1] == 337
        self.node_update = None
        if self.kind == "temporal":
            return self.predict(x[..., 1:], g, q, active, issue)
        p, _, (u, _, ff) = self.predict(x[..., :-1], g, q, active, issue - 1)
        z = self.prior_head(self.ref_hidden)
        ref = self.ref_last + 0.25 * z[..., 0]
        sd = 2 + 38 * z[..., 1].sigmoid()
        fr = z[..., 2:]
        fr = fr * (0.9 / (1 + fr.square().sum(-1, keepdim=True))).sqrt()
        valid = active & x[..., -1].isfinite() & x[..., -169:-1].isfinite().any(-1)
        obsnow = (x[..., -1].nan_to_num() - 80) / 45
        innovation = (obsnow - ref) * valid
        norm = innovation * 45 / sd
        self.prior = (p, ref)
        aux = (
            (innovation.square() + 0.015 * (sd.log() + 0.5 * norm.square())) * valid
        ).sum() / valid.sum().clamp_min(1)
        if self.kind in ("graph", "joint"):
            msg = t.stack([innovation, norm.clamp(-6, 6), sd / 20, valid.float()], -1)
            self.node_update = (
                0.2 * self.inject(t.cat([self.ref_hidden, msg], -1)) * valid[..., None]
            )
        mu, level, (s, r, f) = self.predict(x[..., 1:], g, q, active, issue)
        self.penalty = aux * 0.5
        if self.kind == "aux":
            return mu, level, (s, r, f)
        idx, edge, allow, xy = links(g, q, valid, 16)
        a = normalize(-xy.norm(dim=-1) / 50 - edge[..., 2].abs(), allow)
        local = (
            a * gather(innovation, idx) * t.exp((edge[..., 2] * 0.5).clamp(-1, 1))
        ).sum(-1)
        gain = t.zeros_like(local)
        reduction = gain
        if self.kind == "joint":
            w = valid / (1 - fr.square().sum(-1)).clamp_min(0.09)
            ft = fr.transpose(1, 2) * w[:, None]
            # SPD 16x16 system. Solve via fixed differentiable Newton-Schulz steps.
            mat = self.eye16 + ft @ fr
            inv = self.eye16 / mat.norm(dim=(-1, -2), keepdim=True)
            for _ in range(13):
                inv = inv @ (2 * self.eye16 - mat @ inv)
            fq = ff[:, :, 1]
            gain = (fq @ (inv @ (ft @ norm[..., None]))).squeeze(-1) * u[:, :, 1] / 45
            reduction = ((fq - fq @ inv) * fq).sum(-1)
            self.inverse_error = (mat @ inv - self.eye16).abs().amax()
        # Similar valid times: previous h1 becomes current h0.
        delta = t.cat([p[..., 1:] - mu[..., :6], t.zeros_like(mu[..., :1])], -1)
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
        update = self.update(t.cat([features, geo, self.correction(self.context)], -1))
        mu = mu + 0.35 * update[..., 0].sigmoid() * delta + 0.2 * update[..., 1].tanh()
        s = s * (0.25 * update[..., 2].tanh()).exp()
        f = f + 0.08 * update[..., 3:].tanh()
        f = f / (f.square().sum(-1, keepdim=True) / 0.9).clamp_min(1).sqrt()
        return mu, level, (s, r, f)


def check():
    args, y = obs.batch(*(x[0] for x in tr.schedule(17, 8)))
    for arm in arms:
        t.manual_seed(17)
        net = Model(arm).cuda()
        p, _, par = net(*args)
        loss = (
            (p - y.nan_to_num()).square().mean()
            + 0.035 * tr.composite(p, par, y, args[2])
            + 0.35 * net.penalty
        )
        loss.backward()
        assert all(
            t.isfinite(v.grad).all() for v in net.parameters() if v.grad is not None
        )
        for layer in (
            [net.long.qkv, net.key, net.head.params[-1]]
            + ([net.prior_head[-1][-1]] if arm != "temporal" else [])
            + ([net.inject[-1], net.update[-1]] if arm in ("graph", "joint") else [])
        ):
            assert layer.weight.grad.abs().sum() > 0
        with t.no_grad():
            p2 = net(*args[:-1], t.randn_like(args[-1]))[0]
            t.testing.assert_close(p, p2)
            if arm != "temporal":
                prior = net.prior
                changed = args[0].clone()
                changed[..., -1] += 50
                net(changed, *args[1:])
                for a, b in zip(prior, net.prior):
                    t.testing.assert_close(a, b)
            if arm == "joint":
                assert net.inverse_error.item() < 0.001
        print("passed", arm, flush=True)


if __name__ == "__main__":
    check()
    if sys.argv[1] == "run":
        tr.Memory = Model
        tr.out = out
        tag = out / "wrapper"
        sig = hashlib.sha256(
            Path(__file__).read_bytes()
            + (here.parent / "20261216_v45_temporal/encoders.py").read_bytes()
        ).hexdigest()
        if tag.exists():
            assert tag.read_text() == sig
        tag.write_text(sig)
        plans = {s: tr.schedule(s, 26000) for s in [17, 42]}
        for arm in arms:
            for seed in [17, 42]:
                folder = out / f"{arm}_{seed}"
                if not (folder / "done").exists():
                    start = time.monotonic()
                    tr.train(seed, arm, plans[seed])
                    (folder / "seconds").write_text(str(time.monotonic() - start))
                dest = folder / "dense"
                dest.mkdir(exist_ok=True)
                if not (dest / "errors.npz").exists():
                    net = Model(arm).cuda().eval()
                    net.load_state_dict(
                        t.load(
                            folder / "final.pt", map_location="cpu", weights_only=True
                        )
                    )
                    sp["layouts"].update(extra)
                    ev.layouts = list(extra)
                    try:
                        e = ev.assess(net, dest)
                    finally:
                        ev.layouts = tr.layouts
                    assert np.all(
                        np.isfinite(e)
                        == np.isfinite(np.load(folder / "errors.npz")["errors"][0])
                    )
                    np.savez(
                        dest / "tmp.npz", errors=e, origins=tr.orig, layouts=list(extra)
                    )
                    (dest / "tmp.npz").replace(dest / "errors.npz")
                    del net
                t.cuda.empty_cache()
