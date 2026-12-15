"""Station-neighborhood sequence screening only. Run from repository root."""

from pathlib import Path
import json
import torch
from torch import nn
import numpy as np
import pandas as pd

out = Path(__file__).resolve().parent
root = Path("artifacts/ground_field_v2")
data = root / "data_v1"
cfg = json.loads((root / "tongji_v3/formal_01/contract.json").read_bytes())
sp = cfg["split"]
geo = np.load(data / "geometry.npz")
meta = pd.read_csv(
    data / "split.csv", dtype={"station": str}, keep_default_na=False
).set_index("station")


def groups(role):
    return meta.loc[geo[role + "_ids"]].physical_group.to_numpy()


hours = np.load(data / "hours.npy")
assert (np.diff(hours) == 1).all()


def start(year):
    return int(np.datetime64(f"{year}-01-01", "h").astype(int)) - hours[0]


z = np.load(data / "train.npy", mmap_mode="r")[:, :, 0]
dev = np.load(data / "dev.npy", mmap_mode="r")[:, :, 0]
dates = [
    np.arange(start(2016) + 24, start(2018) - 6, 49),
    np.arange(start(2018) + 6, start(2019) - 6, 49),
    np.array(cfg["origins"]) - hours[0],
]
assert dates[-1].min() >= start(2019) and dates[-1].max() + 6 < start(2020)
used = np.unique(np.concatenate(list(sp["layouts"].values())))
assert set(used) <= set(sp["fit"])
used_groups = set(groups("train")[used])
pool = np.array([i for i in sp["fit"] if groups("train")[i] not in used_groups])
g = groups("train")[pool]
test_groups = np.random.default_rng(1215).permutation(np.unique(g))[:60]
qs = [
    pool[~np.isin(g, test_groups)],
    pool[np.isin(g, test_groups)],
    np.arange(len(geo["dev"])),
]
assert list(map(len, qs)) == [150, 61, 223]
assert not set(groups("train")[qs[0]]) & set(groups("train")[qs[1]])
assert not set(groups("dev")) & set(groups("train"))
keys = [key for key in sp["layouts"] if key.endswith("_0.2")]


for k, t in enumerate(dates):
    keep = np.ones(len(t), bool)
    for key in keys:
        obs = z[
            t[:, None, None] + np.arange(-6, 1)[None, :, None],
            np.array(sp["layouts"][key]),
        ]
        keep &= np.isfinite(obs).all(1).any(1)
    print("excluded", k, hours[t[~keep]], flush=True)
    dates[k] = t[keep]


def batch(key, k):
    c = np.array(sp["layouts"][key])
    t = dates[k]
    idx = qs[k]
    q = geo["dev" if k == 2 else "train"][idx]
    p = geo["train"][c]
    xy = (p[None, :, :2] - q[:, None, :2]) * 1000
    d = np.linalg.norm(xy, axis=-1)
    u = xy / d.clip(1e-4)[..., None]
    x = z[t[:, None, None] + np.arange(-6, 1)[None, :, None], c].astype(float)
    ok = np.isfinite(x).all(1).astype(float)
    assert ok.sum(1).min() > 0
    x = np.nan_to_num(x) * ok[:, None]
    series = []
    static = []
    for scale in (30, 120, 300):
        w = np.exp(-d.astype(float) / scale)
        den = (ok @ w.T).clip(1e-12)
        m = (x @ w.T) / den[:, None]
        if scale == 30:
            anchor = m[:, -1]
        static.extend([m[:, -1], (ok * p[:, 2]) @ w.T / den - q[:, 2], np.log(den)])
        series.append(m - m[:, -1:])
        for j in (0, 1):
            a = w * u[:, :, j]
            moment = (x @ a.T - m * (ok @ a.T)[:, None]) / den[:, None]
            static.append(moment[:, -1])
            series.append(moment - moment[:, -1:])
    for period in (24, 8766):
        phase = hours[t, None] * 2 * np.pi / period
        static.extend([np.sin(phase), np.cos(phase)])
    static.extend([q[None, :, 2], q[None, :, -1]])
    b = np.stack(np.broadcast_arrays(*static), -1)
    seq = np.stack(series, -1).transpose(0, 2, 1, 3)[:, :, :6]
    target = (dev if k == 2 else z)[t[:, None, None] + np.arange(7), idx[:, None]]
    return b, seq, target - anchor[..., None]


def prepare(k):
    arrays = list(zip(*(batch(key, k) for key in keys)))
    return [
        torch.tensor(np.stack(a), device="cuda", dtype=torch.float32) for a in arrays
    ]


class Probe(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.head = nn.Sequential(nn.Linear(45, 64), nn.SiLU(), nn.Linear(64, 7))
        self.core = (
            nn.Sequential(nn.Flatten(), nn.Linear(54, 64), nn.SiLU(), nn.Linear(64, 24))
            if arm == "mlp"
            else (nn.GRU if arm == "gru" else nn.LSTM)(9, 24, batch_first=True)
        )

    def forward(self, b, x):
        if self.arm == "sync":
            x = torch.zeros_like(x)
        if self.arm == "radial":
            x = x * mask
        h = self.core(x) if self.arm == "mlp" else self.core(x)[0][:, -1]
        return self.head(torch.cat([b, h], -1)) * 15


torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
mask = torch.tensor([1.0, 0, 0] * 3, device="cuda")
sets = [prepare(k) for k in range(3)]
for j in (0, 1):
    a = sets[0][j].reshape(-1, sets[0][j].shape[-1])
    mu, sd = a.mean(0), a.std(0).clamp_min(1e-5)
    for k in range(3):
        sets[k][j] = (sets[k][j] - mu) / sd
        assert torch.isfinite(sets[k][j]).all()


def flat(t):
    return [a.flatten(0, 2) for a in t]


b, x, y = flat(sets[0])
rows = []
checks = []
for seed in (17, 42):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    ids = torch.randint(len(b), (1000, 512), generator=gen, device="cuda")
    perm = [
        torch.rand(*s[1].shape[:2], 1, 6, 1, device="cuda", generator=gen).argsort(3)
        for s in sets
    ]
    shuffled = [
        s[1].gather(3, p.expand_as(s[1])).flatten(0, 2) for s, p in zip(sets, perm)
    ]
    for arm in ("sync", "radial", "shuffle", "mlp", "gru", "lstm"):
        torch.manual_seed(seed)
        model = Probe(arm).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        train_x = shuffled[0] if arm == "shuffle" else x
        for i in ids:
            err = model(b[i], train_x[i]) - y[i]
            loss = err.nan_to_num().square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            for k in (1, 2):
                v, h, target = flat(sets[k])
                if arm == "shuffle":
                    h = shuffled[k]
                pred = torch.cat(
                    [model(a, c) for a, c in zip(v.split(4096), h.split(4096))]
                )
                assert torch.isfinite(pred).all()
                e = (pred - target).reshape_as(sets[k][2])
                scores = e.square().nanmean(1).sqrt().nanmean(1).cpu().numpy()
                if arm in ("lstm", "gru"):
                    for tag, altered in [
                        ("shuffle", shuffled[k]),
                        ("reverse", h.flip(1)),
                        ("flip_direction", ((h * sd + mu) * (2 * mask - 1) - mu) / sd),
                    ]:
                        pp = torch.cat(
                            [
                                model(a, c)
                                for a, c in zip(v.split(4096), altered.split(4096))
                            ]
                        )
                        ee = (pp - target).reshape_as(sets[k][2])
                        diff = (
                            ee.square().nanmean(1).sqrt().nanmean(1).cpu().numpy()
                            - scores
                        )
                        for key, row in zip(keys, diff):
                            checks.append(
                                [seed, arm, 2017 + k, key, tag, *row, row[1:].mean()]
                            )
                for key, row in zip(keys, scores):
                    rows.append(
                        [
                            seed,
                            arm,
                            2017 + k,
                            key,
                            sum(p.numel() for p in model.parameters()),
                            *row,
                            row[1:].mean(),
                        ]
                    )
        print(seed, arm, flush=True)
df = pd.DataFrame(
    rows,
    columns=[
        "seed",
        "arm",
        "year",
        "layout",
        "params",
        *[f"h{i}" for i in range(7)],
        "forecast",
    ],
)
assert len(df) == 72 and df.notna().all().all()
df.to_csv(out / "scores.csv", index=False)
print(df.groupby(["year", "arm"])[["params", "h0", "forecast", "h6"]].mean().round(4))

tests = pd.DataFrame(
    checks,
    columns=[
        "seed",
        "arm",
        "year",
        "layout",
        "test",
        *[f"h{i}" for i in range(7)],
        "forecast",
    ],
)
assert len(tests) == 72 and tests.notna().all().all()
tests.to_csv(out / "interventions.csv", index=False)
print(tests.groupby(["year", "arm", "test"])[["forecast", "h6"]].mean().round(4))
