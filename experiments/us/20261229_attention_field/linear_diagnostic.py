"""Post-protocol reference: best fixed linear reader for the synthetic mixture.

Reuses the exact held-out trajectories. No fitting, tuning or station data.
"""
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from planar_field import (HOURS, NETWORKS, GAPS, SCALES, SPEEDS, TRAIN_SPEEDS,
                          MEAN, NOISE, LEADS, basis, states, layout, draw, observe)
from spectral import write

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "artifacts/ground_field_v2/attention_field/planar/evaluation"
MODELS = [f"{b}_{v}_{s}" for b, v, s in product(("attention", "111"), "CD", (17,42))]


def operator(grid, speeds=SPEEDS):
    """Evaluate linear conditional projection with known marginal law."""
    m = grid.mask.sum()
    kyy = np.eye(m)*NOISE**2
    kuy = np.zeros((8*len(LEADS), m))
    kuu = np.zeros((8*len(LEADS),)*2)
    for state, prob in states(speeds):
        a = basis(grid.xy, HOURS, *state)[grid.mask]
        b = basis(grid.q, LEADS, *state).reshape(8*len(LEADS), -1)
        kyy += prob * (a @ a.T)
        kuy += prob * (b @ a.T)
        kuu += prob * (b @ b.T)
    w = solve(kyy, kuy.T, assume_a="pos")
    np.testing.assert_allclose(kyy @ w, kuy.T, rtol=1e-9, atol=1e-9)
    return w, kuu - kuy @ w


def metric(a, paired):
    return a[:, ::2] - a[:, 1::2] if paired else a


def stats(pred, fixed, post, true):
    # For each row return the mean over queries, keeping a paired track index.
    change = pred-fixed
    desired = post-fixed
    agg = lambda v: v.mean(axis=1)
    energy, power, product = agg(desired**2), agg(change**2), agg(desired*change)
    excess = agg((pred-post)**2)
    np.testing.assert_allclose(energy-excess, 2*product-power, atol=1e-8)
    return np.stack([energy, power, product, excess, agg((pred-true)**2)], -1)


def summarize():
    scores, laws, tracks = [], [], []
    for template in (80, 81):
        latent = draw(np.random.default_rng([98608, template]), 256)
        paired_draws = []
        for net, gap in product(NETWORKS, GAPS):
            grid = layout(template, net, gap)
            mat, residual = operator(grid)
            train_mat, _ = operator(grid, TRAIN_SPEEDS)
            with np.load(OUT / f"pred_{template}_{net}_{gap}.npz") as q:
                data = {k:q[k].astype(float) for k in MODELS + ["truth","conditional","direction_known"]}
            per_condition = []
            for i, (scale, speed) in enumerate(product(SCALES, SPEEDS)):
                st = observe(grid, latent, scale, speed)
                x = st.obs[:, grid.mask].astype(float) - MEAN
                bank = {k:v[256*i:256*(i+1)] for k,v in data.items()}
                np.testing.assert_allclose(st.latent, bank["truth"], atol=1e-9)
                bank["linear_train"] = (x@train_mat).reshape(256, 8, 7)+MEAN
                bank["linear_eval"] = (x@mat).reshape(256, 8, 7)+MEAN
                trial = []
                for h, paired in product((0,6), (False, True)):
                    axis = "difference" if paired else "point"
                    sub = {k:metric(v[:,:,h], paired) for k,v in bank.items()}
                    if i == 0:
                        trans = metric(np.eye(8), paired).T
                        sigma = trans @ residual[h::7,h::7] @ trans.T
                        laws.append(dict(template=template, network=net, gap=gap, endpoint=axis,
                                         horizon=h, linear_risk=np.diag(sigma).mean()))
                    temp = []
                    for tag in MODELS + ["linear_train","linear_eval","conditional","direction_known"]:
                        moments = stats(sub[tag], sub["linear_eval"], sub["conditional"], sub["truth"])
                        e, p, c, loss, mse = moments.mean(0)
                        scores.append(dict(template=template,network=net,gap=gap,scale=scale,speed=speed,
                                           horizon=h,endpoint=axis,model=tag,nonlinear_energy=e,
                                           move_energy=p,inner=c,excess=loss,latent_mse=mse))
                        if tag in MODELS:
                            temp.append(moments[:,0]-moments[:,3])
                    trial.append(np.stack(temp).reshape(2,4,256).mean(1))
                per_condition.append(np.stack(trial))
            paired_draws.append(np.mean(per_condition, axis=0))
        tracks.append(np.mean(paired_draws, axis=0))
    diff = np.concatenate(tracks, axis=-1)
    rng = np.random.default_rng(99375)
    w = np.hstack([rng.multinomial(256, np.ones(256)/256, size=4096) for _ in range(2)])
    boot = w @ diff.reshape(8, -1).T/512
    avg = diff.reshape(8,-1).mean(1)
    s = boot.std(0, ddof=1)
    crit = np.quantile(abs((boot-avg)/s).max(1),.95)
    ci = []
    for j,(h,axis,net) in enumerate(product((0,6), ("point","difference"), ("attention","111"))):
        ci.append(dict(horizon=h,endpoint=axis,backbone=net,
                       linear_minus_model=avg[j],low=avg[j]-crit*s[j],high=avg[j]+crit*s[j]))
    dest = HERE / "linear_results"
    write(dest/"laws.csv", laws)
    write(dest/"excess.csv", scores)
    write(dest/"diagnostic.csv", ci)
    print(json.dumps(ci, indent=1))


if __name__ == "__main__":
    summarize()
