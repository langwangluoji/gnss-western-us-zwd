"""Period folding, station-token attention and terrain-conditioned hybrid."""

import run45 as base
from run45 import t, np, tr, pd, root, here, out, sys, json, hashlib, Path
from encoders import Candidate, Bank, nn, F, normalize, mlp
from run import geom

extra_arms = ["period", "inverted", "hybrid"]


class ExtraBank(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.arm = kind
        self.n = 288 if kind == "period" else 336
        self.register_buffer("caps", t.tensor([24, 72, 168, 336]))
        if kind == "period":
            self.conv = nn.Sequential(
                nn.Conv2d(2, 8, 3, padding=1), nn.SiLU(), nn.Conv2d(8, 8, 3, padding=1)
            )
            self.out = mlp(8, 48, 96)
            freq = 2 * t.pi * t.arange(288)[None] / t.tensor([12, 24, 48])[:, None]
            self.register_buffer("basis", t.cat([freq.cos(), freq.sin()]))
        elif kind == "inverted":
            self.embed = mlp(672 + 8, 96, 64)
            self.qkv = nn.Linear(64, 192)
            self.out = nn.Sequential(nn.LayerNorm(64), mlp(64, 96, 96))
        else:
            self.patch = Bank("adaptive")
            self.short = nn.Sequential(
                nn.Conv1d(2, 16, 3, padding=1),
                nn.SiLU(),
                nn.Conv1d(16, 16, 3, padding=2, dilation=2),
                nn.SiLU(),
            )
            self.fast = nn.Linear(16, 96)
            self.slow = mlp(42, 48, 96)
            self.gate = mlp(8 + 3 + 3 + 16, 40, 3)
            table = (
                pd.read_csv(root / "dem_v1/station_terrain.csv")
                .set_index("station")
                .loc[np.r_[geom["train_ids"], geom["dev_ids"]]]
            )
            ok = (
                (table.fraction_5 >= 0.5)
                & table.relief_5.notna()
                & table.east_5.notna()
                & table.north_5.notna()
            )
            vals = np.stack(
                [
                    table.relief_5 / 200,
                    np.hypot(table.east_5, table.north_5) * 10,
                    ok.astype(float),
                ],
                -1,
            )
            vals[~ok] = 0
            gg = t.tensor(np.vstack([geom["train"], geom["dev"]]), dtype=t.float32)
            key = self.key(gg)
            assert key.unique().numel() == len(key)
            idx = key.argsort()
            self.register_buffer("keys", key[idx], persistent=False)
            self.register_buffer(
                "terrain", t.tensor(vals, dtype=t.float32)[idx], persistent=False
            )

    def key(self, g):
        return g[..., 0] + g[..., 1] * 0.371 + g[..., 2] * 0.017

    def forward(self, unused):
        x, g, act, issue = self.inputs
        own, q = self.own
        b, s = x.shape[:2]
        gx = t.cat([g, q], 1)
        full = t.cat(
            [
                x[..., -self.n :].masked_fill(~act[..., None], float("nan")),
                own[..., -self.n :],
            ],
            1,
        )
        ok = full.isfinite()
        ok[:, :s, -7:] = False
        z = ((full.nan_to_num() - 80) / 45) * ok
        valid = ok.any(-1, keepdim=True)
        raw = t.stack([z, ok.float()], 2).flatten(0, 1)
        self.weights = z.new_zeros(b, s, 4)
        self.mass = self.weights
        if self.arm == "period":
            center = z.sum(-1, keepdim=True) / ok.sum(-1, keepdim=True).clamp_min(1)
            proj = (((z - center) * ok) @ self.basis.T).reshape(b, -1, 2, 3)
            w = (proj.square().sum(2) + 1e-6).sqrt().div(24).softmax(-1)
            desc = []
            for k in [12, 24, 48]:
                h = self.conv(raw.reshape(len(raw), 2, -1, k)).flatten(2)
                desc.append((h * raw[:, 1:]).sum(-1) / raw[:, 1:].sum(-1).clamp_min(1))
            enc = self.out((t.stack(desc, 1) * w.reshape(-1, 3, 1)).sum(1)).reshape(
                b, -1, 96
            )
        elif self.arm == "inverted":
            h = self.embed(t.cat([z, ok.float(), gx], -1))
            a, k, v = (
                self.qkv(h).reshape(b, -1, 3, 4, 16).permute(2, 0, 3, 1, 4).unbind()
            )
            # Only reference stations are keys/values. Targets never attend to one another.
            w = normalize(
                (a @ k[:, :, :s].transpose(-1, -2)) * 0.25, valid[:, None, None, :s, 0]
            )
            enc = self.out(h + (w @ v[:, :, :s]).transpose(1, 2).flatten(2))
        else:
            self.patch.inputs = self.inputs
            self.patch.own = self.own
            long = t.cat([self.patch(None), self.patch.target], 1)
            recent = self.short(raw[:, :, -24:]).mean(-1).reshape(b, -1, 16)
            count = ok.unflatten(-1, (14, 24)).sum(-1)
            avg = z.unflatten(-1, (14, 24)).sum(-1) / count.clamp_min(1)
            slow = self.slow(
                t.cat([avg, F.pad(avg.diff(dim=-1), (1, 0)), count / 24], -1)
            )
            key = self.key(gx).contiguous()
            idx = t.searchsorted(self.keys, key).clamp_max(len(self.keys) - 1)
            frac = t.stack([ok[..., -n:].float().mean(-1) for n in [24, 168, 336]], -1)
            w = self.gate(t.cat([gx, self.terrain[idx], frac, recent], -1)).softmax(-1)
            enc = (w[..., None] * t.stack([self.fast(recent), long, slow], 2)).sum(2)
            self.weights = self.patch.weights
        enc = enc * valid
        self.target = enc[:, s:]
        return enc[:, :s]


class Extended(Candidate):
    def __init__(self, name):
        a = name.removeprefix("lag")
        if a in extra_arms:
            super().__init__(("lag" if name.startswith("lag") else "") + "shared")
            self.long = ExtraBank(a)
        else:
            super().__init__(name)


base.Candidate = tr.Memory = Extended
if __name__ == "__main__":
    base.arms = extra_arms
    if sys.argv[1] == "check":
        base.check()
    else:
        scores = json.loads((out / "selection.json").read_text())
        marker = out / "extended"
        sig = hashlib.sha256(
            Path(__file__).read_bytes() + (out / "wrapper").read_bytes()
        ).hexdigest()
        if marker.exists():
            assert sig == marker.read_text()
        marker.write_text(sig)
        plans = {s: base.design(s, 26000) for s in (17, 42)}

        def fit(a):
            scores[a] = float(np.mean([base.run(a, s, p) for s, p in plans.items()]))

        for a in extra_arms:
            fit(a)
        winner = min([k for k in scores if not k.startswith("lag")], key=scores.get)
        if "lag" + winner not in scores:
            fit("lag" + winner)
        print(scores)
        (out / "expanded.json").write_text(json.dumps(scores, indent=2))
