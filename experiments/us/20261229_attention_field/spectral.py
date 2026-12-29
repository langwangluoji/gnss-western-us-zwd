"""Post-protocol calculations for the Gaussian cases. No fitting or trial selection.

Conditional on the full transport and layout, isolate linear sensor messages.
All original networks have additional paths. K here applies to an entire site.
"""
from pathlib import Path
from itertools import product
import csv
import numpy as np
from scipy.linalg import cho_factor, cho_solve, block_diag, solve_triangular

from planar_field import NETWORKS, GAPS, HOURS, NOISE, states, basis, layout

HERE = Path(__file__).resolve().parent


def write(path, records):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def bounds(a, b, counts, widths=(1, 2, 4, 8), sd=NOISE):
    """u=bz, y=az+noise. Return per-coordinate excess risk bounds.

    Lower: each individual station conditional on all the others, take max.
    Upper: feasible bank built from blockwise SVD and globally refit decoder.
    """
    assert sum(counts) == len(a) and min(counts) > 0 and sd > 0
    m = len(b)
    cov = a @ a.T + sd**2 * np.eye(len(a))
    precision = cho_solve(cho_factor(cov), np.eye(len(a)))
    cross = b @ a.T
    beta = cross @ precision
    explained = np.sum(beta * cross) / m
    full = np.sum(b**2) / m - explained
    local, messages = [], []
    i = 0
    for n in counts:
        s = slice(i, i+n)
        i += n
        # Cholesky factor G of the conditional precision. Conditional
        # covariance = G^{-T} G^{-1}. We only need the singular values.
        g = np.linalg.cholesky(precision[s, s])
        w = solve_triangular(g, beta[:, s].T, lower=True)
        local.append(np.linalg.svd(w, compute_uv=False)**2 / m)
        # Compress the contribution of the i-th station to the full predictor.
        r = np.linalg.cholesky(cov[s, s])
        _, _, vt = np.linalg.svd(beta[:, s] @ r, full_matrices=False)
        messages.append(solve_triangular(r.T, vt.T, lower=False).T)

    rows = []
    for k in widths:
        if not k:
            upper = explained
        else:
            l = block_diag(*[p[:k] for p in messages])
            c = cross @ l.T
            recovered = np.sum(c.T * cho_solve(cho_factor(l @ cov @ l.T), c.T)) / m
            upper = explained - recovered
        lower = max(s[k:].sum() for s in local)
        assert 0 <= lower <= upper + 1e-7 and full > -1e-7
        assert not rows or upper <= rows[-1]["feasible"] + 1e-7
        if k >= m:
            assert abs(upper) < 1e-7
        rows.append(dict(K=k, full=full, explained=explained,
                         necessary=lower, feasible=max(upper, 0.)))
    return rows


def diagnostics():
    rows = []
    for mode, gap in product(NETWORKS, GAPS):
        for endpoint in ("point", "pair"):
            pooled = {}
            for template in (80, 81):
                grid = layout(template, mode, gap)
                n = grid.mask.sum(axis=1)
                for state, prob in states():
                    scale, speed, d = state
                    a = basis(grid.xy, HOURS, *state)[grid.mask]
                    b = basis(grid.q, np.array([0]), *state)[:, 0]
                    if endpoint == "pair":
                        b = b[::2] - b[1::2]
                    for result in bounds(a, b, n[n > 0]):
                        k = result.pop("K")
                        cell = (scale, speed, k)
                        sums = pooled.setdefault(cell, dict(weight=0., **dict.fromkeys(result, 0.)))
                        sums["weight"] += prob
                        for key, value in result.items():
                            sums[key] += value * prob
            for (scale, speed, k), totals in sorted(pooled.items()):
                weight = totals.pop("weight")
                row = dict(network=mode, gap=gap, endpoint=endpoint,
                           L=scale, speed=speed, K=k)
                row.update({a:round(b/weight, 10) for a,b in totals.items()})
                if speed == 0:
                    assert row["feasible"] < 1.e-7
                rows.append(row)
    write(HERE/"spectral_results"/"known_transport.csv", rows)
    print("Analytic scenarios (equal mean over templates and directions)", len(rows))


def line_check():
    """Probe the *trained* linear operators at unit inputs to get population risk."""
    import torch as t
    from line_model import OUT, LagBank, VAR
    from line_train import digest
    import json
    rows = []
    t.set_num_threads(1)
    x = t.zeros(4, 2, 11)
    x[:, 0, :4] = t.eye(4)
    x[:, 0, 4:8] = 1
    for arm, k, seed in product("AB", [1, 4], [17, 42]):
        folder = OUT / f"{arm}{k}_{seed}"
        rec = json.loads((folder/"receipt.json").read_text(encoding="utf8"))
        assert rec["step"] == 5000 and rec["checkpoint"] == digest(folder/"last.pt")
        net = LagBank(arm, k).double()
        net.load_state_dict(t.load(folder/"last.pt", weights_only=True, map_location="cpu")["weights"])
        with t.no_grad():
            mat = net(x.double()).numpy().T
        rank = np.linalg.matrix_rank(mat)
        if arm == "A":
            assert rank <= k
        for r in [1, 4]:
            risk = 1 - 2*np.trace(mat[:r])/r + VAR*np.sum(mat[:r]**2)/r
            bound = 1 - (min(k,r)/r if arm=="A" else 1)/VAR
            assert risk + 1e-12 >= bound
            rows.append(dict(arm=arm, K=k, seed=seed, targets=r, rank=rank,
                             exact_mse=risk, lower=bound))
    write(HERE/"spectral_results"/"linear_probe.csv", rows)
    print("Linear population risk checks", len(rows))


if __name__ == "__main__":
    import sys
    if "--line" in sys.argv:
        line_check()
    else:
        diagnostics()
