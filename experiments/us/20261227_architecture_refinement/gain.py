"""A single encoding through t-1, then an innovation-only learned update."""
import torch as t
from reuse import original


def condition(params, refs, innovation, valid):
    """Conditional mean for distinct query and reporting sites, in normalized units."""
    s, f = params
    sd, fr = refs
    w = valid / (1 - fr.square().sum(-1)).clamp_min(.09)
    ft = fr.transpose(1, 2) * w[:, None]
    rhs = ft @ (innovation * 45 / sd).unsqueeze(-1)
    mat = t.eye(fr.shape[-1], device=fr.device, dtype=fr.dtype) + ft @ fr
    # solve_ex avoids host synchronization in the training CUDA graph.
    state = t.linalg.solve_ex(mat, rhs).result
    gain = (f.flatten(1, 2) @ state).reshape_as(s) * s / 45
    return gain


class Increment(original.Experiment):
    def __init__(self):
        super().__init__("111")
        del self.inject, self.update, self.correction
        self.local_gain = original.mlp(6, 16, 6)
        t.nn.init.zeros_(self.local_gain[-1].weight)
        t.nn.init.zeros_(self.local_gain[-1].bias)

    def cache(self, x, g, q, active, issue):
        """336 past bins ending at issue-1. No value from the update hour."""
        assert x.shape[-1] == 336
        p, _, (s, r, f) = self.predict(x, g, q, active, issue - 1)
        z = self.prior_head(self.ref_hidden)
        ref = self.ref_last + .25 * z[..., 0]
        sd = 2 + 38 * z[..., 1].sigmoid()
        fr = z[..., 2:]
        fr = fr * (.9 / (1 + fr.square().sum(-1, keepdim=True))).sqrt()
        age = x[..., -168:].isfinite().flip(-1).float().argmax(-1)
        age = t.where(x[..., -168:].isfinite().any(-1), age + 1, 169)
        return (p, s, r, f, ref, sd, fr, age, g, q, active)

    def assimilate(self, packet, report):
        p, s, _, f, ref, sd, fr, age, g, q, active = packet
        valid = active & report.isfinite()
        error = ((report.nan_to_num() - 80) / 45 - ref) * valid
        z = 45 * error / sd
        global_move = condition((s[..., 1:], f[:, :, 1:]), (sd, fr), error, valid)
        ix, edge, keep, xy = original.links(g, q, valid, 16)
        dist = xy.norm(dim=-1)
        dz = edge[..., 2]
        w = original.normalize(-dist / 50 - dz.abs(), keep)
        attributes = t.stack([edge[..., 3], dz, original.gather(age, ix).log1p(),
                              original.gather(sd, ix) / 20, original.gather(z, ix).abs().clamp_max(8),
                              s[..., 1, None].expand_as(dz) / 20], -1)
        gate = self.local_gain(attributes).tanh()
        delta = original.gather(error, ix) * (dz / 2).clamp(-1, 1).exp()
        local = (gate * (w * delta)[..., None]).sum(-2)
        analytic = p[..., 1:] + global_move
        return analytic + local, analytic, (error, z, valid)

    def forward(self, x, g, q, active, issue, own=None):
        saved = self.cache(x[..., :-1], g, q, active, issue)
        posterior, _, (error, z, valid) = self.assimilate(saved, x[..., -1])
        sd = saved[5]
        penalty = ((error.square() + .015 * (sd.log() + .5 * z.square())) * valid).sum()
        return saved[:4], posterior, penalty / valid.sum().clamp_min(1)


def objective(outputs, target, q):
    (p, s, r, f), update, penalty = outputs

    def point(pred, truth):
        return sum(original.objective(pred[i:i+1], None, truth[i:i+1], q[i:i+1], "111")
                   for i in range(2)) * .5

    return (point(p, target) + .035 * original.composite(p, (s, r, f), target, q)
            + .175 * penalty + point(update, target[..., 1:]))
