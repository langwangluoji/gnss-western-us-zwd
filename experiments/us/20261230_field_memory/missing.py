"""Asymmetric queries and informative reporting: closed-form risk plus repeated learning."""
import argparse
from math import pi
import numpy as np
from scipy.special import ndtri
import pandas as pd

from diagnostics import PILOT, intervals, read, check_table

P = .2
Z = ndtri(1-P/2)
CUT = 2*Z*np.exp(-Z**2/2)/np.sqrt(2*pi)
IDS = range(22700, 22748)


def kernel(d, b, q):
    # Near, far, B, query. Stationary, conditional on a shared direction.
    x, t = np.array([d, -d, b, q]), np.array([-1., -1., 0., 0.])
    covs = []
    for v in (18, -18):
        a = x-t*v
        r = np.sqrt(3)*np.abs(a[:, None]-a)/20
        c = 400*(1+r)*np.exp(-r-abs(t[:, None]-t)/12)
        covs.append(c+np.diag([9, 9, 9, 0]))
    return np.stack(covs)


def readers(k):
    # Prediction minus truth as a linear form. Use the unconditional pooled
    # reader in every scenario. Only the evaluation law changes with reporting.
    a = np.zeros((4, 4))
    a[:, 3] = -1
    for i in (0, 1):
        sub = [i, 2]
        a[i, sub] = np.linalg.solve(k[np.ix_(sub, sub)], k[sub, 3])
        a[2+i, i] = .5
    return a


def moments(cs, mode, reported):
    if mode not in ("random", "tail"):
        raise ValueError(mode)
    # Conditioning on an absolute tail leaves means zero. Each component has
    # the same B variance, so observing the flag does not change mixture priors.
    scale = 0 if mode == "random" else CUT/(P if reported else P-1)
    slopes = cs[:, :, 2]/np.sqrt(cs[:, 2, 2, None])
    return np.mean(cs+scale*slopes[:, :, None]*slopes[:, None, :], axis=0)


def draw(cs, mode, reported, seed, n):
    rng = np.random.default_rng(seed)
    sign = rng.integers(2, size=n)
    u, noise = rng.uniform(size=n), rng.normal(size=(n, 3))
    if mode == "tail":
        u = np.where(u < .5, u*P, 1-(1-u)*P) if reported else P/2+u*(1-P)
    z = ndtri(np.clip(u, 1e-14, 1-1e-14))
    out = np.empty((n, 4))
    for i, k in enumerate(cs):
        rows = sign == i
        col = k[:, 2]/np.sqrt(k[2, 2])
        idx = [0, 1, 3]
        rest = (k-np.outer(col, col))[np.ix_(idx, idx)]
        out[rows] = z[rows, None]*col
        out[np.ix_(rows, idx)] += noise[rows] @ np.linalg.cholesky(rest).T
    return out


def train(present, missing_a_y, weights, expected):
    # Separate interfaces: the second sample has only A+, A- and Y.
    if missing_a_y.shape[1] != 3:
        raise ValueError("missing group must exclude B")
    cost = (present @ weights.T)**2
    v, x = [(cost[:, i]-cost[:, i+1]).reshape(-1, 128).mean(1) for i in (0, 2)]
    aux = (.5*missing_a_y[:, :2] - missing_a_y[:, 2:])**2
    mu = (aux[:, 0]-aux[:, 1]).reshape(-1, 512).mean(1)
    return dict(direct=v, raw=v-x, centered=v-.8*(x-mu), oracle=v-(x-expected))


def panel():
    rows = []
    for template in IDS:
        rng = np.random.default_rng([61284, template])
        d, b, q = rng.uniform(14, 22), rng.uniform(31, 41), rng.uniform(-10, 10)
        mixed = kernel(d, b, q)
        pooled = mixed.mean(0)
        w = readers(pooled)
        for law, cs in (("M", mixed), ("G", np.stack([pooled, pooled]))):
            for mode in ("random", "tail"):
                observed = moments(cs, mode, True)
                missed = moments(cs, mode, False)
                np.testing.assert_allclose(P*observed+(1-P)*missed, pooled, atol=1e-10)
                r = np.diag(w @ observed @ w.T)
                theta, ex = r[0]-r[1], r[2]-r[3]
                a = np.diag(w[2:] @ missed @ w[2:].T)
                missing_ex = a[0]-a[1]
                yes = draw(cs, mode, True, [71389, template, 1], 128*128)
                no = draw(cs, mode, False, [71389, template, 0], 128*512)[:, [0, 1, 3]]
                estimates = train(yes, no, w, ex)
                bias = dict(direct=0., raw=-ex, centered=.8*(missing_ex-ex), oracle=0.)
                for name, estimates_i in estimates.items():
                    wrong = np.mean((estimates_i < 0) != (theta < 0))
                    rows.append([template, law, mode, name, d, b, q, theta, ex, missing_ex,
                                 bias[name], estimates_i.mean(), wrong, abs(theta)*wrong,
                                 int(theta*(theta+bias[name]) < 0)])
    return pd.DataFrame(rows, columns=("template law mode rule d b q theta ex missing_ex bias "
                                       "mean_estimate wrong regret population_flip").split())


def summarize(df):
    cols = {}
    table = []
    for (law, mode), group in df.groupby(["law", "mode"]):
        base = group[group.rule == "direct"].set_index("template").regret
        for key, data in group.groupby("rule"):
            tab = data.set_index("template")
            assert set(tab.index) == set(IDS) and len(tab) == len(IDS)
            diff = tab.regret-base
            table.append([law, mode, key, tab.bias.abs().mean(), tab.population_flip.sum(),
                          tab.wrong.mean(), tab.regret.mean(), diff.mean()])
            if key != "direct":
                cols[law, mode+"_"+key, "delta_regret"] = (diff, None)
    return (pd.DataFrame(table, columns=("law mode rule abs_bias flips wrong regret "
                                          "delta_regret").split()),
            intervals(cols, 71520, 48).rename(columns={"arch": "law"}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    publish = p.parse_args().write
    if publish:
        panel().to_csv(PILOT/"missing_units.csv", index=False, float_format="%.13g")
    else:
        check_table(panel(), "missing_units")
    results = summarize(read("missing_units"))
    for name, table in zip(("missing_summary", "missing_intervals"), results):
        if publish:
            table.to_csv(PILOT/(name+".csv"), index=False, float_format="%.12g")
        else:
            check_table(table, name)
        print(table.round(5).to_string(index=False))
