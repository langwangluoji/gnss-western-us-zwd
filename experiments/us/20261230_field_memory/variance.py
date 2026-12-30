"""Controlled variance reduction under exchangeable early observations."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import rate_probe as rp
import memory_fields as mf
from paired import frozen
from diagnostics import PILOT, intervals, read, check_table

CAL = range(22500, 22516)
EVAL = range(22600, 22648)
SIZES = (32, 128, 512)


@torch.no_grad()
def contrasts(run, ids, n=8192):
    net, _ = frozen(run)
    mf.GROUPS["variance"] = ids
    try:
        obs, coords = mf.probe(run["law"], "variance", n)
    finally:
        del mf.GROUPS["variance"]
    v, g = [torch.as_tensor(z, device=rp.DEVICE) for z in (obs, coords)]
    codes = rp.codebook(v[:, :2])
    x = (.5*codes - v[:, None, 3:4]).square()
    control = (x[:, :, 1]-x[:, :, 0]) * torch.sign(g[:, 2:3])
    target = torch.empty_like(control)
    for i in range(5):
        rate = torch.full((len(v),), i, device=rp.DEVICE)
        for k in range(0, len(v), 2048):
            j = slice(k, k+2048)
            err = rp.losses(net, v[j], g[j], codes[j], rate[j])
            target[j, i] = err[:, 0, 1]-err[:, 1, 1]
    return tuple(400*a.cpu().numpy().astype(float).reshape(len(ids), n, 5)
                 for a in (target, control))


def moments(v, x):
    cv, cx = v-v.mean(1, keepdims=True), x-x.mean(1, keepdims=True)
    return np.stack([(cv*cv).mean(1), (cx*cx).mean(1), (cv*cx).mean(1)], axis=-1)


def evaluate(v, x, beta, size):
    # Selection uses disjoint training blocks, all actions are scored with a
    # common independent test half. Only release the paired cost difference.
    first, second = np.split(v, 2, axis=1)
    if len(first[0]) % size:
        raise ValueError("incomplete block")
    base = first.reshape(len(v), -1, size, 5).mean(2)
    ctrl = x[:, :first.shape[1]].reshape(base.shape[0], -1, size, 5).mean(2)
    mid = (base < 0).mean(1)
    rates = np.stack([mid, (base-ctrl < 0).mean(1), (base-beta*ctrl < 0).mean(1)], axis=-1)
    out = second.mean(1)
    return np.concatenate([rates, out[:, :, None]], axis=-1)


def run_panel():
    train, units = [], []
    for run in json.loads((PILOT/"rate_run.json").read_text(encoding="utf8"))["logs"]:
        key = [run["law"], run["arch"]]
        cal = moments(*contrasts(run, CAL))
        beta = cal[:, :, 2].sum(0)/cal[:, :, 1].sum(0)
        for k, item in zip(CAL, cal):
            for rate, row in zip(rp.RATES, item):
                train.append([*key, k, rate, *row])
        v, x = contrasts(run, EVAL)
        metric = moments(v, x)
        choices = [evaluate(v, x, beta, s) for s in SIZES]
        for i, k in enumerate(EVAL):
            for j, rate in enumerate(rp.RATES):
                units.append([*key, k, rate, *metric[i, j], *np.concatenate([r[i, j] for r in choices])])
        print(*key, beta, flush=True)
    cols = "law arch template rate var_v var_x cov".split()
    policy = [f"{name}_{n}" for n in SIZES for name in ("plain", "paired", "adjusted", "cost")]
    for name, data, names in (("variance_cal", train, cols), ("variance_units", units, cols+policy)):
        pd.DataFrame(data, columns=names).to_csv(PILOT/(name+".csv"), index=False, float_format="%.12g")
    src = [Path(__file__), mf.HERE/"variance_design.json", mf.HERE/"paired.py", PILOT/"rate_run.json"]
    mf.write(PILOT/"variance_run.json", {p.name: mf.file_sha(p) for p in src})


def summarize(calibration, checks):
    rows, effects = [], {}
    for (law, arch, bits), test in checks.groupby(["law", "arch", "rate"]):
        fit = calibration[(calibration.law == law) & (calibration.arch == arch)
                          & (calibration.rate == bits)]
        assert set(fit.template) == set(CAL) and set(test.template) == set(EVAL)
        beta = fit["cov"].sum()/fit.var_x.sum()
        def ratio(alpha):
            return (test.var_v+alpha**2*test.var_x-2*alpha*test["cov"]).sum()/test.var_v.sum()
        rows.append([law, arch, bits, beta, ratio(1), ratio(beta)])
    for (law, arch), group in checks.groupby(["law", "arch"]):
        for n in SIZES:
            for rule in ("paired", "adjusted"):
                effect = (group[f"{rule}_{n}"]-group[f"plain_{n}"])*group[f"cost_{n}"]
                effects[arch, law+"_"+rule, "n"+str(n)] = (effect.groupby(group.template).mean(), None)
    tab = pd.DataFrame(rows, columns="law arch rate beta paired_ratio adjusted_ratio".split())
    return tab, intervals(effects, 49071, 48)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit", action="store_true")
    fit = parser.parse_args().fit
    if fit:
        if (PILOT/"variance_run.json").exists():
            raise FileExistsError("Frozen records")
        torch.use_deterministic_algorithms(True)
        run_panel()
    for name, value in json.loads((PILOT/"variance_run.json").read_text(encoding="utf8")).items():
        assert mf.file_sha((PILOT if name == "rate_run.json" else mf.HERE)/name) == value
    reports = summarize(read("variance_cal"), read("variance_units"))
    for key, frame in zip(("variance_summary", "variance_intervals"), reports):
        if fit:
            frame.to_csv(PILOT/(key+".csv"), index=False, float_format="%.12g", na_rep="NA")
        else:
            check_table(frame, key)
        print(frame.round(5).to_string(index=False))
