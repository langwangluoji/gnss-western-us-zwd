"""Frozen readout diagnostic. Selection operates on pre-announced geometry only."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import memory_fields as mf
from diagnostics import PILOT, read, intervals, check_table
import rate_probe as rp


def design(g):
    d = (np.abs(g[:, 0])*20-18)/4
    b = (np.abs(g[:, 2])*20-36)/5
    return np.column_stack([np.ones(len(g)), d, b])


def solve(x, scores):
    # One row per template, five observations corresponding to the five rates.
    fit = np.linalg.lstsq(x, scores, rcond=None)[0]
    pooled = np.linalg.lstsq(x, scores.mean(1), rcond=None)[0]
    np.testing.assert_allclose(pooled, fit.mean(1), atol=1e-8)
    return fit, pooled, scores.mean(0)


def frozen(run):
    path = mf.ART/"rate"/("rate_"+run["law"]+"_"+run["arch"]+".pt")
    assert mf.file_sha(path) == run["weights"]
    weights = torch.load(path, map_location="cpu", weights_only=True)
    net = rp.RateReader(run["arch"])
    net.load_state_dict(weights["reader"])
    actors = [rp.scorer(), rp.scorer()]
    for actor, key in zip(actors, ("blind", "informed")):
        actor.load_state_dict(weights[key])
    return net.to(rp.DEVICE).eval(), actors


@torch.no_grad()
def costs(run, ids, n=4096):
    net, actors = frozen(run)
    mf.GROUPS["audit_set"] = ids
    try:
        raw, pos = mf.probe(run["law"], "audit_set", n)
    finally:
        del mf.GROUPS["audit_set"]
    x = design(pos[::n].astype(float))
    v = torch.as_tensor(raw, device=rp.DEVICE)
    g = torch.as_tensor(pos, device=rp.DEVICE)
    z = rp.codebook(v[:, :2])
    out = torch.empty((len(v), 5, 2, 2), device=rp.DEVICE)
    act = torch.empty((len(ids), 5, 2), device=rp.DEVICE)
    for i in range(5):
        rates = torch.full((len(g),), i, device=rp.DEVICE)
        for j in range(0, len(v), 2048):
            ix = slice(j, j+2048)
            out[ix, i] = 400*rp.losses(net, v[ix], g[ix], z[ix], rates[ix])
        for k, actor in enumerate(actors):
            act[:, i, k] = actor(rp.rank_inputs(g[::n], rates[::n], k)).flatten()
    means = out.reshape(len(ids), n, 5, 2, 2).double().mean(1).cpu().numpy()
    return x, means, act.cpu().numpy()


def selection(x, fit, pooled, const, act):
    dim = (len(x), 5)
    return dict(linear=x @ fit < 0, pooled=np.broadcast_to((x @ pooled < 0)[:, None], dim),
                rate_only=np.broadcast_to(const < 0, dim), mlp=act[:, :, 1] < 0,
                blind_mlp=act[:, :, 0] < 0, near=np.ones(dim, bool), far=np.zeros(dim, bool))


def panel():
    logs = json.loads((PILOT/"rate_run.json").read_text(encoding="utf8"))["logs"]
    tr, te = [], []
    for run in logs:
        role = [run["law"], run["arch"]]
        x, loss, _ = costs(run, range(22300, 22364))
        delta = loss[:, :, 0, 1]-loss[:, :, 1, 1]
        fit, pooled, const = solve(x, delta)
        for i, (geo, arr) in enumerate(zip(x, delta)):
            tr.append([*role, i+22300, *geo, *arr])
        g, outcomes, act = costs(run, range(22400, 22496))
        for i in range(len(g)):
            for j, bits in enumerate(rp.RATES):
                te.append([*role, i+22400, bits, *g[i], *outcomes[i, j].ravel(), *act[i, j]])
        print(*role, "mean training contrasts", const, flush=True)
    train = pd.DataFrame(tr, columns=["law", "arch", "template", "one", "d", "b", *rp.RATES])
    test = pd.DataFrame(te, columns=("law arch template rate one d b no_near yes_near no_far "
                                     "yes_far blind informed").split())
    for name, df in (("paired_train", train), ("paired_units", test)):
        df.to_csv(PILOT/(name+".csv"), index=False, float_format="%.12g")
    sources = [Path(__file__), mf.HERE/"paired_design.json", PILOT/"rate_run.json"]
    mf.write(PILOT/"paired_run.json", {p.name: mf.file_sha(p) for p in sources})


def analyze(train, test):
    rows, weights, contrasts = [], [], {}
    for (law, arch), sub in train.groupby(["law", "arch"]):
        assert set(sub.template) == set(range(22300, 22364))
        x = sub[["one", "d", "b"]].values
        labels = sub[list(rp.RATES)].values
        fit, pooled, const = solve(x, labels)
        for j, name in enumerate(rp.RATES):
            weights.append([law, arch, name, *fit[:, j], const[j]])
        tab = test[(test.law == law) & (test.arch == arch)].sort_values(["template", "rate"])
        assert set(tab.template) == set(range(22400, 22496))
        assert tab.groupby("template").rate.nunique().min() == 5
        assert tab.groupby("template").blind.nunique().max() == 1
        g = tab[["one", "d", "b"]].values.reshape(96, 5, 3)
        assert np.max(abs(g-g[:, :1])) == 0
        act = tab[["blind", "informed"]].values.reshape(96, 5, 2)
        decision = selection(g[:, 0], fit, pooled, const, act)
        cost = tab[["no_near", "yes_near", "no_far", "yes_far"]].values.reshape(96, 5, 2, 2)
        result = {key: np.where(near[:, :, None], cost[:, :, 0], cost[:, :, 1])
                  for key, near in decision.items()}
        for name, idx in (("ends", [0, 4]), ("all", list(range(5))),
                          *((b, [i]) for i, b in enumerate(rp.RATES))):
            live = result["linear"][:, idx].mean(1)
            for strategy, risks in result.items():
                other = risks[:, idx].mean(1)
                dx, dy = (live-other).T
                rows.append([law, arch, name, strategy, decision[strategy][:, idx].mean(),
                             *other.mean(0), dx.mean(), dy.mean(), (dx-dy).mean()])
                if name in ("ends", "all") and strategy in ("pooled", "near", "far", "rate_only"):
                    comp = law+"_"+name+"_"+strategy
                    contrasts[arch, comp, "delta_B"] = (dy, None)
                    if strategy == "pooled":
                        contrasts[arch, comp, "delta_no_B_pct"] = (100*dx, other[:, 0])
                        contrasts[arch, comp, "D"] = (dx-dy, None)
    summary = pd.DataFrame(rows, columns=("law arch rates control near_rate no_B with_B "
                                         "linear_minus_control_no linear_minus_control_B D").split())
    coeff = pd.DataFrame(weights, columns="law arch rate intercept d b rate_only".split())
    return summary, coeff, intervals(contrasts, 55212, 96)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", action="store_true")
    fit = ap.parse_args().fit
    if fit:
        if (PILOT/"paired_run.json").exists():
            raise FileExistsError("Use a clean output directory")
        torch.use_deterministic_algorithms(True)
        panel()
    files = json.loads((PILOT/"paired_run.json").read_text(encoding="utf8"))
    for src, sha in files.items():
        assert mf.file_sha((PILOT if src == "rate_run.json" else mf.HERE)/src) == sha
    data = analyze(read("paired_train"), read("paired_units"))
    for name, table in zip(("paired_summary", "paired_coefficients", "paired_intervals"), data):
        if fit:
            table.to_csv(PILOT/(name+".csv"), index=False, float_format="%.12g", na_rep="NA")
        else:
            check_table(table, name)
    print(data[2].query('contrast.str.endswith("pooled")', engine="python").to_string(index=False))
