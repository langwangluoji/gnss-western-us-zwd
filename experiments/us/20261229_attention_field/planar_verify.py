"""Read-only CPU audit of planar/evaluation. Run python -B planar_verify.py.

Only the synthetic input generator is reused. No model imports, score imports,
GPU, or station data. Refit the oracle in coefficient space, then reconstruct
the six tables from the cached per-trajectory values.
"""

import csv
import hashlib
import json
import math
import os
from dataclasses import replace
from itertools import product
from pathlib import Path

for var in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "2"

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import logsumexp

from planar_field import draw, layout, observe


HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "artifacts/ground_field_v2/attention_field/planar"
TEMPLATES, REPS = (80, 81), 256
NETS, GAPS = ("even", "thin", "cluster"), ("dispersed", "contiguous")
SCALES, SPEEDS = (60, 135), (0, 12, 18, 24)
DISTANCES = (20, 50, 90, 160)
SEEDS, BACKBONES = (17, 42), ("attention", "111")
MODELS = tuple(f"{b}_{v}_{s}" for b, v, s in product(BACKBONES, "CD", SEEDS))
TARGETS = MODELS + ("conditional", "direction_known")
INDEX = {
    "primary": "contrast endpoint",
    "overview": "model horizon endpoint",
    "geometry": "template network gap",
    "conditions": "template network gap scale_km speed_kmh model endpoint separation_km",
    "interaction": "network backbone scale_km separation_km",
    "frozen": "template model scale_km speed_kmh test endpoint",
}


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def check_files(root):
    folder = root / "evaluation"
    receipt, lock = (read(folder / name) for name in ("receipt.json", "lock.json"))
    require(receipt["lock"] == sha(folder / "lock.json") and
            lock["scores"] == sha(HERE / "planar_score.py"), "evaluation files")
    require((lock["templates"], lock["reps"], lock["seed"], lock["bootstrap_seed"]) ==
            (list(TEMPLATES), REPS, 98608, 99375), "evaluation draws")
    require(receipt["physical_trajectories"] == 512 and
            receipt["paired_observation_cases"] == 24576 and
            receipt["control_cases_excluded_from_primary"], "sample count")
    for name in ("planar_field.py", "planar.py", "real_models.py", "planar_design.json"):
        require(lock["source"][name] == sha(HERE / name), name)
    schedule, monitor, sizes = {}, set(), {}
    require(set(lock["weights"]) == set(MODELS), "model list")
    for model in MODELS:
        src = root / model
        fit, manifest = read(src/"receipt.json"), read(src/"lock.json")
        b, v, seed = model.split("_")
        require(fit["lock"] == sha(src/"lock.json") and
                fit["checkpoint"] == sha(src/"last.pt") == lock["weights"][model] and
                manifest["source"] == lock["source"] and
                fit["updates"] == manifest["steps"] == 5000 and manifest["batch"] == 4,
                model + " checkpoint")
        for record in (fit, manifest):
            require((record["backbone"], record["variant"], record["seed"]) ==
                    (b, v, int(seed)), model + " identity")
        require(schedule.setdefault(seed, fit["train"]) == manifest["training"] == fit["train"]
                and fit["dev"] == manifest["monitoring"]
                and sizes.setdefault(b, manifest["parameters"]) == manifest["parameters"],
                model + " pairing")
        monitor.add(fit["dev"])
    require(len(set(schedule.values()) | monitor) == 3 and len(monitor) == 1, "draws")
    tables = {}
    require(set(receipt["outputs"]) == set(INDEX), "table list")
    for name, spec in receipt["outputs"].items():
        path = folder / (name + ".csv")
        require(sha(path) == spec["sha256"], str(path))
        with path.open(encoding="utf8", newline="") as f:
            rows = list(csv.DictReader(f))
        require(len(rows) == spec["rows"], name + " rows")
        tables[name] = rows
    return Audit(tables)


class Audit:
    """Match each keyed row once and reject extra, duplicate or missing data."""

    def __init__(self, tables):
        self.pending = {}
        for name, rows in tables.items():
            for row in rows:
                key = (name, *(str(float(row[s])) if s == "separation_km" else str(row[s])
                               for s in INDEX[name].split()))
                require(key not in self.pending, f"duplicate {key}")
                self.pending[key] = row

    def compare(self, name, key, **values):
        fields = INDEX[name].split()
        record = self.pending.pop((name, *(str(float(x)) if s == "separation_km" else str(x)
                                         for s, x in zip(fields, key, strict=True))))
        require(set(record) == set(INDEX[name].split()) | set(values), name + " columns")
        # Some raw network outputs and their RMS shifts are accumulated as fp32.
        tol = 1e-9 if name in ("primary", "interaction", "geometry") else 3e-6
        for field, x in values.items():
            y = record[field]
            ok = y == "" if x == "" else math.isclose(float(y), x, rel_tol=tol, abs_tol=tol)
            require(ok, f"{name} {key} {field} expected {x}, found {y}")

    def finish(self):
        require(not self.pending, f"{len(self.pending)} unchecked rows")


def cached(folder, name):
    path = folder / (name + ".npz")
    require(sha(path) == read(path.with_suffix(".json"))["sha256"], name)
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)
    require(all(np.isfinite(a).all() for a in arrays.values()), name + " nonfinite")
    return arrays


def close(a, b, label, atol=2e-7):
    np.testing.assert_allclose(a, b, atol=atol, rtol=1e-9, err_msg=label, equal_nan=False)


def difference(a):
    return -np.diff(a.reshape(len(a), -1, 2, a.shape[-1]), axis=2).squeeze(2)


def oracle(grid, reports, directions, noise=2.):
    """Independent 128-dimensional posterior using the determinant lemma.

    P = I + A' A / variance. The conditional log likelihood up to constants
    uses the residual at the posterior mean plus the squared coefficient norm.
    """
    n = len(reports)
    require(np.array_equal(np.isfinite(reports), np.broadcast_to(grid.mask, reports.shape)),
            "support")
    y = reports[:, grid.mask].T.astype(float) - 80.
    u = np.arange(.5, 64.)
    theta = np.pi * (3 - np.sqrt(5)) * u
    freq = np.array([np.cos(theta), np.sin(theta)]) * np.sqrt(-2*np.log(u / 64))
    axis = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]])
    sites, time = np.where(grid.mask)
    hours = np.r_[-24, -12:1][time]
    coords = np.vstack((grid.xy[sites], np.repeat(grid.q, 7, axis=0)))
    t = np.r_[hours, np.tile(np.arange(7), len(grid.q))]
    logs, means, variance, classes = [], [], [], []
    for length, speed in product(SCALES, SPEEDS):
        for d in (range(1, 5) if speed else [0]):
            phase = (coords - np.outer(t, axis[d]*speed)) @ (freq / length)
            phi = np.column_stack((np.cos(phase), np.sin(phase))) * 2.5
            a, b = phi[:len(sites)], phi[len(sites):]
            dif = b.reshape(-1, 2, 7, 128)
            b = np.vstack((b, (dif[:, 0]-dif[:, 1]).reshape(-1, 128)))
            chol = cho_factor(np.eye(128) + a.T @ a / noise**2)
            z = cho_solve(chol, a.T @ y / noise**2)
            cost = np.sum(((y - a @ z)/noise)**2, axis=0) + np.sum(z**2, axis=0)
            prior = 1./(32 if speed else 8)
            logs.append(np.log(prior) - np.log(chol[0].diagonal()).sum() - cost/2)
            means.append((b @ z).T)
            variance.append((b * cho_solve(chol, b.T).T).sum(1))
            classes.append(d)
    ll, mu = np.asarray(logs), np.asarray(means)
    p = np.exp(ll - logsumexp(ll, axis=0))
    cond = np.einsum("ij,ijk->jk", p, mu)
    var = p.T @ np.array(variance) + np.einsum("ij,ijk->jk", p, mu*mu) - cond**2
    prob = np.column_stack([p[np.array(classes) == d].sum(0) for d in range(5)])
    masked = np.where(np.array(classes)[:, None] == directions, ll, -np.inf)
    known = np.einsum("ij,ijk->jk", np.exp(masked-logsumexp(masked, axis=0)), mu)
    m = len(grid.q) * 7
    reshape = lambda x: x.reshape(n, -1, 7)
    return dict(conditional=80 + reshape(cond[:, :m]), direction_known=80 + reshape(known[:, :m]),
                point_variance=reshape(var[:, :m]), pair_variance=reshape(var[:, m:]),
                probabilities=prob)


def check_design(template, audit):
    grids = {}
    for net, gap in [*product(NETS, GAPS), ("even", "snapshot")]:
        g = grids[net, gap] = layout(template, net, gap)
        even = grids["even", "dispersed"]
        close(g.q, even.q, "query matching")
        close(np.linalg.norm(g.q[::2]-g.q[1::2], axis=1), DISTANCES, "query distance")
        used = g.mask.any(axis=1)
        age = 13 - np.where(g.mask, np.arange(14), -1).max(1)
        if gap == "snapshot":
            require(not g.mask[:, :-1].any() and np.array_equal(used, even.mask[:, -1]),
                    "current only")
        else:
            require(used.sum() == (12 if net == "thin" else 24), "site count")
            if net == "thin":
                close(g.xy, even.xy, "thinned sites")
                require(not (g.mask & ~grids["even", gap].mask).any(), "nested support")
            if net == "cluster":
                close(g.mask, grids["even", gap].mask, "cluster mask")
            base = grids[net, "dispersed"]
            close(g.xy, base.xy, "layout")
            close(g.mask.sum(1), base.mask.sum(1), "report count")
            close(g.mask[:, ::-1].argmax(1), base.mask[:, ::-1].argmax(1), "age")
            for line in g.mask[used]:
                gaps = np.flatnonzero(~line[1:11])
                spacing = np.diff(gaps)
                require(len(gaps) == 4 and (np.all(spacing == 1) if gap == "contiguous"
                        else np.all(spacing >= 2)), "omissions")
        dz = g.xy[used, None] - g.q
        polar = np.sort(np.angle(dz[..., 0]+1j*dz[..., 1]), axis=0)
        angles = np.diff(polar, axis=0, append=polar[:1]+2*np.pi)
        audit.compare("geometry", (template, net, gap), references=used.sum(),
                      reports=g.mask.sum(), mean_age_h=age[used].mean(),
                      mean_nearest_km=np.linalg.norm(dz, axis=-1).min(0).mean(),
                      mean_largest_gap_deg=np.rad2deg(angles.max(0)).mean())
    return grids


def validate_panel(data, grid, episodes, snapshot):
    samples = [observe(grid, episodes, l, v) for l, v in product(SCALES, SPEEDS)]
    for field, key in (("latent", "truth"), ("noisy", "noisy"), ("direction", "direction")):
        close(data[key], np.concatenate([getattr(x, field) for x in samples]),
              "regenerated " + key)
    obs = np.concatenate([x.obs for x in samples])
    expected = oracle(grid, obs, data["direction"])
    for k, x in expected.items():
        close(data[k], x, "oracle " + k)
    require(set(data) == set(TARGETS) | {"truth", "noisy", "direction", "probabilities",
                                        "point_variance", "pair_variance"}, "panel variables")
    for name in TARGETS:
        require(data[name].shape == (len(obs), 8, 7), name)
    if snapshot:
        close(data["probabilities"], np.tile([.25, .1875, .1875, .1875, .1875],
                                             (len(obs), 1)), "no velocity evidence")
        for name in (*MODELS, "conditional"):
            cells = data[name].reshape(2, 4, -1, 8, 7)
            close(cells, np.broadcast_to(cells[:, :1], cells.shape), "snapshot speed invariance")


def rmse(a, b):
    return np.sqrt(np.mean((a-b)**2))


def metrics(y, obs, mu, pred, center):
    p, z = pred.astype(float)-center, y-center
    pp, zz = np.mean(p*p), np.mean(z*z)
    return dict(excess_mse=np.mean((pred-mu)**2), latent_rmse=rmse(pred, y),
                noisy_rmse=rmse(pred, obs), amplitude=np.sqrt(pp/zz),
                cosine=np.mean(p*z)/np.sqrt(pp*zz))


def check_panel_scores(data, meta, audit, n):
    """Return D-C by length, speed, trajectory, seed, backbone, endpoint."""
    losses = {}
    for name in MODELS:
        residual = (data[name] - data["conditional"])[..., :1]
        vals = np.column_stack(((residual**2).mean((1, 2)), difference(residual)[..., 0]**2))
        losses[name] = vals.reshape(2, 4, n, 5)
    for i, (length, speed) in enumerate(product(SCALES, SPEEDS)):
        sl = slice(i*n, (i+1)*n)
        prob = data["probabilities"][sl]
        correct = (prob.argmax(-1) == data["direction"][sl]).mean()
        entropy = -np.sum(prob[prob > 0]*np.log(prob[prob > 0]))/n
        for name in TARGETS:
            arrays = [data[k][sl, :, :1] for k in ("truth", "noisy", "conditional", name)]
            paired = [difference(a) for a in arrays]
            for j, km in enumerate((0, *DISTANCES)):
                endpoint = "difference" if j else "point"
                if j:
                    scores = metrics(*(a[:, j-1] for a in paired), 0.)
                    var = data["pair_variance"][sl, j-1, 0]
                else:
                    scores = metrics(*arrays, 80.)
                    var = data["point_variance"][sl, :, 0]
                audit.compare("conditions", (*meta, length, speed, name, endpoint, km),
                              separation_over_L=km/length, map_accuracy=correct,
                              entropy=entropy, posterior_variance=var.mean(), **scores)
    return np.stack([np.stack([losses[f"{b}_D_{s}"] - losses[f"{b}_C_{s}"]
                     for b in BACKBONES], axis=-2) for s in SEEDS], axis=-3)


def check_overview(panels, audit):
    for endpoint in ("point", "difference"):
        paired = endpoint == "difference"

        def pooled(key):
            x = np.concatenate([p[key] for p in panels])
            return difference(x) if paired else x

        var = np.concatenate([p["pair_variance" if paired else "point_variance"]
                              for p in panels]).mean((0, 1))
        y, obs, mu = map(pooled, ("truth", "noisy", "conditional"))
        for name in TARGETS:
            pred = pooled(name)
            for h in range(7):
                scores = metrics(y[..., h], obs[..., h], mu[..., h], pred[..., h],
                                 0. if paired else 80.)
                delta = pred[..., h]-pred[..., 0]
                audit.compare("overview", (name, h, endpoint), **scores,
                              posterior_variance=var[h],
                              temporal_delta_rmse=rmse(delta, y[..., h]-y[..., 0]),
                              persistence_rmse=rmse(pred[..., 0], y[..., h]))


def check_frozen(frozen, panel, template, grid, episodes, audit, n):
    """Pair original inputs to the held speed and regenerate lower-noise data."""
    ix = np.r_[2*n:3*n, 6*n:7*n]
    close(frozen["truth"], panel["truth"][ix], "paired truth")
    close(frozen["oracle"], panel["conditional"][ix], "paired conditional")
    reverse = np.concatenate([observe(grid, episodes, l, 18, True).latent for l in SCALES])
    close(frozen["reversed_truth"], reverse, "reversed trajectory")
    close(reverse[..., 0], frozen["truth"][..., 0], "velocity reversal at issue")
    rng = np.random.default_rng([65281, template])
    noise = (episodes.obs_noise + rng.normal(size=episodes.obs_noise.shape)*np.sqrt(12.))/4.
    extra = [observe(grid, replace(episodes, obs_noise=noise), l, 18) for l in SCALES]
    lower = oracle(grid, np.concatenate([a.obs for a in extra]),
                   np.concatenate([a.direction for a in extra]), noise=1.)
    close(frozen["independent4_oracle"], lower["conditional"], "four readings")
    for model in MODELS:
        close(frozen[model], panel[model][ix], "original model")
        np.testing.assert_allclose(frozen[model+"_split4"], frozen[model], atol=.002, rtol=2e-5)
        for i, length in enumerate(SCALES):
            sl = slice(i*n, (i+1)*n)
            for trial in ("original", "copy2", "copy4", "split4", "independent4",
                          "swap_same", "swap_opposite", "reverse"):
                key = model if trial == "original" else model+"_"+trial
                ref = "independent4_oracle" if trial == "independent4" else "oracle"
                values = [frozen[k][sl, :, :1] for k in (key, model, "truth", ref)]
                for endpoint in ("point", "difference"):
                    p, base, y, mu = values if endpoint == "point" else map(difference, values)
                    mse = np.mean((p-y)**2)
                    audit.compare("frozen", (template, model, length, 18, trial, endpoint),
                                  max_change=np.abs(p-base).max(), rms_change=rmse(p, base),
                                  mse=mse, delta_mse=mse-np.mean((base-y)**2),
                                  excess_mse="" if trial == "reverse" else np.mean((p-mu)**2))


def inference(delta):
    """Order: template, layout, outage, scale, speed, track, seed, model, endpoint.

    Each vector under the bootstrap retains both seeds and all 48 conditions.
    """
    n = delta.shape[5]
    require(delta.shape == (2, 3, 2, 2, 4, n, 2, 2, 5), "factorial dimensions")
    rng = np.random.default_rng(99375)
    counts = rng.multinomial(n, np.full(n, 1/n), size=(2, 4096))

    def bootstrap(x):
        return sum(w @ block.reshape(n, -1) for w, block in zip(counts, x))/(2*n)

    cell = delta.mean(axis=(1, 2, 3, 4))
    cell = np.stack((cell[..., 0], cell[..., 1:].mean(axis=-1)), axis=-1)
    effects = np.concatenate([cell, cell[..., 0:1, :] - cell[..., 1:2, :]], axis=-2)
    seeds = effects.mean((0, 1)).reshape(2, 6)
    estimate = seeds.mean(0)
    draws = bootstrap(effects.mean(axis=2))
    se = draws.std(axis=0, ddof=1)
    max_t = (np.abs(draws - estimate) / np.maximum(1e-12, se)).max(1)
    threshold = float(np.quantile(max_t, .95))
    main = {}
    for i, key in enumerate(product(("attention_D-C", "111_D-C", "attention_D-C_minus_111_D-C"),
                                    ("point", "difference"))):
        lo, hi = estimate[i] + np.array([-1, 1])*se[i]*threshold
        passed = int(hi < 0 and seeds[:, i].max() < 0) if i < 4 else ""
        main[key] = dict(delta_mse=estimate[i], seed17=seeds[0, i], seed42=seeds[1, i],
                         se=se[i], simultaneous_low=lo, simultaneous_high=hi,
                         critical=threshold, support_benefit=passed)
    # Outage contrast by distance, [template, layout, scale, track, backbone, pair].
    gap = (delta[:, :, 1, ..., 1:] - delta[:, :, 0, ..., 1:]).mean(axis=(3, 5))
    secondary = {}
    for i, net in enumerate(NETS[1:], 1):
        diff = gap[:, i] - gap[:, 0]
        boot = bootstrap(diff.swapaxes(1, 2)).reshape(-1, 2, 2, 4)
        low, high = np.quantile(boot, [.025, .975], axis=0)
        for j, k, m in product(range(2), range(2), range(4)):
            key = net, BACKBONES[k], SCALES[j], DISTANCES[m]
            secondary[key] = dict(separation_over_L=DISTANCES[m]/SCALES[j],
                gap_change_even=gap[:, 0, j, :, k, m].mean(),
                gap_change_alternative=gap[:, i, j, :, k, m].mean(),
                interaction=diff[:, j, :, k, m].mean(),
                exploratory_lower=low[j, k, m], exploratory_upper=high[j, k, m])
    return main, secondary


def verify(load, audit, n=REPS):
    panels = []
    delta = np.empty((2, 3, 2, 2, 4, n, 2, 2, 5))
    for i, template in enumerate(TEMPLATES):
        episodes = draw(np.random.default_rng([98608, template]), n)
        grids = check_design(template, audit)
        for (net, gap), grid in grids.items():
            panel = load(f"pred_{template}_{net}_{gap}")
            validate_panel(panel, grid, episodes, gap == "snapshot")
            shifts = check_panel_scores(panel, (template, net, gap), audit, n)
            if gap != "snapshot":
                panels.append(panel)
                delta[i, NETS.index(net), GAPS.index(gap)] = shifts
            if (net, gap) == ("even", "dispersed"):
                check_frozen(load(f"frozen_{template}"), panel, template, grid, episodes, audit, n)
    check_overview(panels, audit)
    main, interaction = inference(delta)
    for name, rows in (("primary", main), ("interaction", interaction)):
        for key, stats in rows.items():
            audit.compare(name, key, **stats)
    audit.finish()
    return main


if __name__ == "__main__":
    audited = verify(lambda name: cached(OUT/"evaluation", name), check_files(OUT))
    print("Verified 512 paired tracks, 24576 cases, 8 models, posteriors and 6 tables.")
    print("Lead 0, excess MSE in synthetic mm^2. Negative D-C favors D.")
    for (contrast, endpoint), row in audited.items():
        lo, hi = row["simultaneous_low"], row["simultaneous_high"]
        direction = "negative" if hi < 0 else ("positive" if lo > 0 else "includes zero")
        status = {"": "interaction", 0: "benefit unconfirmed", 1: "benefit supported"}
        print(f"{contrast} {endpoint}: {row['delta_mse']:+.6f} "
              f"simultaneous 95% [{lo:+.6f}, {hi:+.6f}] ({direction}), "
              f"seeds {row['seed17']:+.6f}/{row['seed42']:+.6f}, "
              f"{status[row['support_benefit']]}")
