"""Budget-aware two-site pilot. The only inputs to the writer are geometry and rate."""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.special import ndtri
import torch
from torch import nn

import memory_fields as fields
from memory_fields import ART, HERE, PRIOR, file_sha, write
from slot_probe import Readout, SEED, DEVICE
from theory_check import pair_cov, four_cells, quantized_risk

RATES = ("1", "2", "3", "4", "full")
EVAL = range(22200, 22296)


def sample(law, train, n):
    group = "train" if train else "new_rate"
    if not train:
        fields.GROUPS[group] = EVAL
    try:
        return [torch.as_tensor(a, device=DEVICE) for a in fields.probe(law, group, n)]
    finally:
        if not train:
            del fields.GROUPS[group]


def codebook(values):
    """Fixed equiprobable codes decoded to marginal centroids. No use of B."""
    codes = []
    for bits in range(1, 5):
        edge = ndtri(np.linspace(0, 1, 2**bits+1))
        center = -np.diff(np.exp(-.5*edge**2)) * 2**bits / np.sqrt(2*np.pi)
        scale = np.sqrt(1+.15**2)
        ids = torch.bucketize(values.contiguous(), values.new_tensor(scale*edge[1:-1]))
        codes.append(values.new_tensor(scale*center)[ids])
    return torch.stack([*codes, values], dim=1)


class RateReader(Readout):
    def __init__(self, arch):
        super().__init__(arch)
        self.embed = nn.Embedding(5, 32)

    def forward(self, v, x, seen, rate):
        v, x = torch.where(seen, v, 0.), torch.where(seen, x, 0.)
        z = torch.stack([v, x, x.abs(), self.lags.expand_as(v), seen.float(), x*v], -1)
        z = torch.cat([z, z*z.new_tensor([-1., 1., 1., 1., 1., -1.])])
        h = self.stem(z) + self.embed(rate.repeat(2))[:, None, :]
        if self.backbone == "transformer":
            h = self.mix(h)
        else:
            loc = z[..., [1, 3]]
            msg = self.edge(torch.cat([h, h.flip(1), loc-loc.flip(1)], -1))
            h = h + self.update(torch.cat([h, msg], -1))
        pos, neg = self.head(h.flatten(1)).squeeze(-1).chunk(2)
        return .5*(pos-neg)


def rank_inputs(geo, rate, informed):
    # Always order slots as near and far for supervision, regardless of mirroring.
    rate_vec = (rate[:, None] == torch.arange(5, device=rate.device)).float()
    return torch.cat([geo[:, [0, 2]].abs(), rate_vec * float(informed)], 1)


def losses(model, v, geo, codes, rates):
    # Both candidate actions, each with B masked then with B reported.
    def pack(a, b):
        mat = torch.stack([a, b[:, None].expand_as(a)], 2)
        return mat.repeat_interleave(2, dim=1).reshape(-1, 2)
    ix = torch.arange(len(v), device=v.device)
    visible = torch.tensor([[1, 0], [1, 1]], device=v.device, dtype=torch.bool).repeat(2*len(v), 1)
    pred = model(pack(codes[ix, rates], v[:, 2]), pack(geo[:, :2], geo[:, 2]),
                 visible, rates.repeat_interleave(4)).reshape(-1, 2, 2)
    loss = (pred - v[:, None, 3:4]).square()
    near = (geo[:, 2] > 0).long()
    return torch.stack([loss[ix, near], loss[ix, 1-near]], 1)


def oracle_costs(template, law):
    rng = np.random.default_rng([49521, template])
    d, b = rng.uniform(14, 22), rng.uniform(31, 41)
    sides = []
    for a in (d, -d):
        c = pair_cov((b-a, 0), (-a, 0))
        costs = [quantized_risk(c, k, law == "G") for k in range(1, 5)]
        sides.append([*costs, four_cells(c)["R11_"+law]])
    return np.array(sides).T


def scorer():
    return nn.Sequential(nn.Linear(7, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(),
                         nn.Linear(32, 1)).to(DEVICE)


def score_model(model, scores, law, arch, smoke=False):
    n = 32 if smoke else 2048
    v, g = sample(law, False, n) if not smoke else sample(law, True, n)
    ids = EVAL if not smoke else list(fields.GROUPS["train"])[:1]
    rows = []
    with torch.no_grad():
        for template, vi, gi in zip(ids, v.split(n), g.split(n)):
            codes = codebook(vi[:, :2])
            ref = oracle_costs(template, law)
            for i, name in enumerate(RATES):
                rate = torch.full((n,), i, device=DEVICE)
                error = losses(model, vi, gi, codes, rate) * 400
                costs = error.double().mean(0).cpu().numpy()
                delta = [float(fn(rank_inputs(gi[:1], rate[:1], j)).item())
                         for j, fn in enumerate(scores)]
                rows.append([law, arch, template, name, *ref[i], *costs.ravel(), *delta])
    return rows


def fit(law, arch, smoke=False):
    torch.manual_seed(SEED)
    v, g = sample(law, True, 32 if smoke else 4096)
    codes = codebook(v[:, :2])
    model = RateReader(arch).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    gen = torch.Generator(device=DEVICE).manual_seed(SEED)

    def sync():
        if DEVICE == "cuda":
            torch.cuda.synchronize()

    def batch(n):
        return torch.randint(len(g), (n,), device=DEVICE, generator=gen)

    def step(loss, optimizer):
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    steps = 4 if smoke else 2000
    sync()
    timer = time.perf_counter()
    for i in range(steps):
        if i == steps*4//5:
            opt.param_groups[0]["lr"] = .0005
        idx = batch(256)
        rate = torch.randint(5, (256,), device=DEVICE, generator=gen)
        step(losses(model, v[idx], g[idx], codes[idx], rate).mean(), opt)
    sync()
    rt = time.perf_counter()-timer
    timer = time.perf_counter()
    model.eval().requires_grad_(False)
    labels = v.new_empty((len(v), 5))
    with torch.no_grad():
        for l in range(0, len(v), 2048):
            j = slice(l, l+2048)
            for i in range(5):
                rate = torch.full((len(v[j]),), i, device=DEVICE)
                err = losses(model, v[j], g[j], codes[j], rate)
                labels[j, i] = err[:, 0, 1]-err[:, 1, 1]
    # Both scorers start identically and train on the same balanced batch.
    scores = [scorer(), scorer()]
    scores[1].load_state_dict(scores[0].state_dict())
    optimizers = [torch.optim.AdamW(s.parameters(), lr=.003) for s in scores]
    rate = torch.arange(5, device=DEVICE).repeat(256)
    for _ in range(steps//2):
        idx = batch(256)
        y = labels[idx].flatten()
        for i, (fn, op) in enumerate(zip(scores, optimizers)):
            features = rank_inputs(g[idx].repeat_interleave(5, 0), rate, i)
            step((fn(features).flatten()-y).square().mean(), op)
    sync()
    st = time.perf_counter()-timer
    dest = ART/("smoke" if smoke else "rate")/f"rate_{law}_{arch}.pt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(reader=model.state_dict(), blind=scores[0].state_dict(),
                    informed=scores[1].state_dict()), dest)
    run = dict(law=law, arch=arch, reader_steps=steps, updates_per_scorer=steps//2,
               reader_seconds=rt, scorer_seconds_with_labels=st, weights=file_sha(dest))
    print(run, flush=True)
    return run, score_model(model, scores, law, arch, smoke)


COLUMNS = ("law arch template rate oracle_near oracle_far no_near yes_near "
           "no_far yes_far score_blind score_informed").split()


def performance(frame):
    out = frame.copy()
    best = np.minimum(out.oracle_near, out.oracle_far)
    out["prefer_near"] = out.score_informed < 0
    out["correct"] = out.prefer_near == (out.oracle_near < out.oracle_far)
    for variant in ["blind", "informed"]:
        near = out["score_"+variant] < 0
        for mode in ("no", "yes", "oracle"):
            out[mode+"_"+variant] = np.where(near, out[mode+"_near"], out[mode+"_far"])
        out["regret_"+variant] = out["oracle_"+variant] - best
    for mode in ("no", "yes"):
        out["delta_"+mode] = out[mode+"_informed"] - out[mode+"_blind"]
    return out


def summary(frame):
    out = performance(frame)
    keys = ("prefer_near correct no_informed yes_informed yes_near yes_far yes_blind "
            "delta_no delta_yes regret_informed regret_blind").split()
    table = []
    for (law, arch), sub in out.groupby(["law", "arch"]):
        for name, group in [*sub.groupby("rate"), ("all", sub),
                            ("ends", sub[sub.rate.isin(["1", "full"])])]:
            by_unit = group.groupby("template")[keys].mean()
            table.append([law, arch, name, *by_unit.mean().tolist()])
    return pd.DataFrame(table, columns=["law", "arch", "rate"]+keys)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    dry = parser.parse_args().smoke
    torch.use_deterministic_algorithms(True)
    dest = ART/"smoke" if dry else HERE/"pilot"
    if not dry and (dest/"rate_run.json").exists():
        raise FileExistsError("Frozen pilot. Use an independent clean output path.")
    logs, raw = [], []
    for law in ("M", "G"):
        for arch in ("transformer", "graph"):
            log, rows = fit(law, arch, dry)
            logs.append(log)
            raw.extend(rows)
    frame = pd.DataFrame(raw, columns=COLUMNS)
    report = summary(frame)
    print(report.to_string(index=False))
    frame.to_csv(dest/"rate_units.csv", index=False, float_format="%.12g")
    report.to_csv(dest/"rate_summary.csv", index=False, float_format="%.12g")
    src = [Path(__file__), HERE/"slot_probe.py", HERE/"memory_fields.py", HERE/"theory_check.py",
           HERE/"rate_design.json", PRIOR/"world.py"]
    write(dest/"rate_run.json", dict(seed=SEED, source={p.name: file_sha(p) for p in src},
                                     torch=str(torch.__version__), logs=logs))
