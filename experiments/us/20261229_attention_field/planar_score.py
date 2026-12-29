"""Matched synthetic evaluation, unchanged checkpoints and fixed interventions."""

from dataclasses import replace
from itertools import product
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch as t

from planar import (BACKBONES, OUT, SEEDS, STEPS, VARIANTS, expand, hardware_guard,
                    lock_file, make, member, sha, signature, write)
from planar_field import (DISTANCE, GAPS, MEAN, NETWORKS, NOISE, SCALES, SPEEDS,
                          Sample, condition, draw, layout, observe, pairs)

EVAL = OUT / "evaluation"
TEMPLATES = (80, 81)
REPS = 256
CELLS = tuple(product(SCALES, SPEEDS))
MEMBERS = tuple(product(BACKBONES, VARIANTS, SEEDS))
POST = ("conditional", "direction_known")


def row_id(key):
    return "_".join(map(str, key))


def checkpoints():
    """Validate all eight fits before calculating evaluation data."""
    models, hashes, schedules = {}, {}, {}
    source = signature()
    for b, v, seed in MEMBERS:
        key = row_id((b, v, seed))
        folder = member(b, v, seed)
        lock = json.loads((folder / "lock.json").read_text(encoding="utf8"))
        receipt = json.loads((folder / "receipt.json").read_text(encoding="utf8"))
        if not (lock["source"] == source and lock["steps"] == receipt["updates"] == STEPS
                and lock["seed"] == seed and lock["variant"] == v and lock["backbone"] == b
                and receipt["checkpoint"] == sha(folder / "last.pt")
                and receipt["lock"] == sha(folder / "lock.json")):
            raise RuntimeError(f"unverified model {key}")
        matching = lock["training"], lock["monitoring"]
        if schedules.setdefault(seed, matching) != matching:
            raise RuntimeError(f"unpaired synthetic samples {key}")
        net = make(b, v)
        ckpt = t.load(folder / "last.pt", map_location="cpu", weights_only=True)
        assert ckpt["step"] == STEPS
        net.load_state_dict(ckpt["net"])
        models[key] = net.eval().cuda()
        hashes[key] = receipt["checkpoint"]
    return models, hashes


def concat(batch_list):
    return Sample(*(np.concatenate([getattr(b, attr) for b in batch_list])
                    for attr in Sample.__annotations__))


def input_block(grid, data, device):
    n = len(data.obs)
    xy = t.as_tensor(grid.xy, device=device, dtype=t.float32).expand(n, -1, -1)
    q = t.as_tensor(grid.q, device=device, dtype=t.float32).expand(n, -1, -1)
    return (t.from_numpy(data.obs).to(device), xy, q,
            t.from_numpy(data.issue).to(device))


@t.no_grad()
def predict(model, x, donor=None, duplicate=None, batch=16):
    branch = model.history_read
    branch.duplicate = duplicate
    results = []
    try:
        for i in range(0, len(x[0]), batch):
            obs = [a[i:i+batch] for a in x]
            n = len(obs[0])
            if donor is not None:
                obs = [t.cat((a, b[i:i+batch])) for a, b in zip(obs, donor)]
                branch.swap = (t.arange(2*n, device=obs[0].device) + n) % (2*n)
            results.append(model(*expand(*obs))[0][:n] * 45 + MEAN)
    finally:
        branch.duplicate = branch.swap = None
    pred = t.cat(results).cpu().numpy()
    if not np.isfinite(pred).all():
        raise FloatingPointError("nonfinite predictions")
    return pred


def donor_ids(directions):
    """Select another trajectory with the same direction and template."""
    ids = np.empty(len(directions), dtype=int)
    for direction in np.unique(directions):
        ix = np.flatnonzero(directions == direction)
        if len(ix) < 2:
            raise ValueError("paired intervention needs >=2 tracks per direction")
        ids[ix] = np.roll(ix, 1)
    return ids


def observe_set(grid, latent):
    return concat([observe(grid, latent, length, speed) for length, speed in CELLS])


def panel(grid, data, models, device, noise=NOISE):
    x = input_block(grid, data, device)
    posterior = condition(grid, data.obs, data.direction, noise=noise)
    ans = dict(truth=data.latent, noisy=data.noisy, conditional=posterior.mean,
               direction_known=posterior.known_direction,
               point_variance=posterior.point_variance, pair_variance=posterior.pair_variance,
               direction=data.direction, probabilities=posterior.direction_prob)
    for tag, model in models.items():
        ans[tag] = predict(model, x)
    return ans


def frozen_panel(grid, latent, models, device, template):
    """All rows in a donor batch share station order, geometry and report mask."""
    def held(bank, reverse=False):
        return concat([observe(grid, bank, length, 18, reverse) for length in SCALES])

    normal, reverse = held(latent), held(latent, True)
    # Compare to a distinctly different information condition: the mean of
    # four independent readings has half the measurement SD.
    extra = np.random.default_rng([65281, template]).normal(size=latent.obs_noise.shape)
    noise4 = (latent.obs_noise + np.sqrt(3) * NOISE * extra) / 4
    avg4 = held(replace(latent, obs_noise=noise4))
    a, r, i4 = (input_block(grid, data, device) for data in (normal, reverse, avg4))
    n = len(latent.z)
    ids = np.concatenate([j*n + donor_ids(latent.direction) for j in range(len(SCALES))])
    assert (normal.direction == normal.direction[ids]).all()
    index = t.tensor(ids, device=device)
    donors = {name: tuple(b.index_select(0, index) for b in obs)
              for name, obs in [("same", a), ("opposite", r)]}
    ans = {"truth": normal.latent, "reversed_truth": reverse.latent,
           "oracle": condition(grid, normal.obs, normal.direction).mean,
           "independent4_oracle": condition(grid, avg4.obs, avg4.direction, noise=NOISE/2).mean}
    for tag, model in models.items():
        base = ans[tag] = predict(model, a)
        ans[tag+"_reverse"] = predict(model, r)
        ans[tag+"_independent4"] = predict(model, i4)
        for name, donor in donors.items():
            ans[tag+"_swap_"+name] = predict(model, a, donor=donor)
        for version in ((0, 2), (0, 4), (0, 4, True)):
            pred = predict(model, a, duplicate=version)
            code = "split4" if len(version) == 3 else f"copy{version[1]}"
            ans[tag+"_"+code] = pred
            if code == "split4":
                np.testing.assert_allclose(pred, base, rtol=2e-5, atol=0.002)
    return ans


def geometry(grid):
    offsets = grid.xy[grid.mask.any(1)][None] - grid.q[:, None]
    separation = np.linalg.norm(offsets, axis=2)
    theta = np.sort(np.arctan2(offsets[..., 1], offsets[..., 0]), axis=1)
    gaps = np.diff(np.column_stack((theta, theta[:, 0] + np.pi*2)), axis=1)
    active = grid.mask.any(1)
    return dict(references=active.sum(), reports=grid.mask.sum(),
                mean_age_h=grid.mask[active, ::-1].argmax(1).mean(),
                mean_nearest_km=separation.min(1).mean(),
                mean_largest_gap_deg=np.degrees(gaps.max(1)).mean())


def cache(path, run):
    stamp = path.with_suffix(".json")
    if stamp.exists():
        if sha(path) != json.loads(stamp.read_text(encoding="utf8"))["sha256"]:
            raise RuntimeError(f"cache changed: {path}")
        with np.load(path, allow_pickle=False) as p:
            return {k: p[k] for k in p.files}
    data = run()
    if not all(np.isfinite(x).all() for x in data.values()):
        raise FloatingPointError(path.name)
    temp = path.with_suffix(".tmp.npz")
    np.savez(temp, **data)
    temp.replace(path)
    write(stamp, {"sha256": sha(path)})
    return data


def errors(pred, truth, noisy, oracle):
    """All forecasts in this function have shape [n, targets, leads]."""
    mse = lambda a: np.mean(a**2)
    amp = np.sqrt(mse(pred - MEAN) / mse(truth - MEAN))
    align = np.mean((pred - MEAN) * (truth - MEAN)) / np.sqrt(mse(pred-MEAN)*mse(truth-MEAN))
    return dict(excess_mse=mse(pred - oracle), latent_rmse=np.sqrt(mse(pred - truth)),
                noisy_rmse=np.sqrt(mse(pred - noisy)), amplitude=amp, cosine=align)


def quality(arrays, key, paired, cols=slice(None)):
    """For differences use zero as the origin, for levels use the physical mean."""
    pred, truth, measured, oracle = [arrays[k] for k in (key, "truth", "noisy", "conditional")]
    if paired:
        pred, truth, measured, oracle = (pairs(a)[:, cols] + MEAN
                                         for a in (pred, truth, measured, oracle))
    return errors(pred, truth, measured, oracle)


def views(arrays, rows, leads):
    return {key: value[rows, :, leads] for key, value in arrays.items() if value.ndim == 3}


def loss_vectors(panel):
    """Excess losses [backbone,variant,seed,point or difference,episode]."""
    def score(key):
        d = panel[key][..., :1] - panel["conditional"][..., :1]
        return np.stack([(y**2).mean((1, 2)) for y in (d, pairs(d))])

    return np.stack([score(row_id(k)) for k in MEMBERS]).reshape(2, 2, 2, 2, -1)


def cell_stats(conditions, label, panel, reps):
    direction = panel["direction"]
    prob = panel["probabilities"]
    for i, (length, speed) in enumerate(CELLS):
        ix = slice(i * reps, (i + 1) * reps)
        p = prob[ix]
        suffix = dict(**label, scale_km=length, speed_kmh=speed)
        now = views(panel, ix, slice(0, 1))
        stats = dict(map_accuracy=(p.argmax(1) == direction[ix]).mean(),
                     entropy=-np.mean((p * np.log(np.maximum(p, 1e-300))).sum(1)))
        keys = [row_id(k) for k in MEMBERS] + list(POST)
        for key in keys:
            conditions.append(dict(**suffix, model=key, endpoint="point",
                separation_km=0, separation_over_L=0, **stats,
                posterior_variance=now["point_variance"].mean(),
                **quality(now, key, False)))
            for j, km in enumerate(DISTANCE):
                conditions.append(dict(**suffix, model=key, endpoint="difference",
                    separation_km=km, separation_over_L=km / length, **stats,
                    posterior_variance=now["pair_variance"][:, j].mean(),
                    **quality(now, key, True, slice(j, j+1))))


def frozen_scores(data, template):
    labels = ("copy2", "copy4", "split4", "independent4", "swap_same",
              "swap_opposite", "reverse")
    n = len(data["truth"]) // len(SCALES)
    results = []
    for j, scale in enumerate(SCALES):
        ix = slice(j*n, (j+1)*n)
        for key in [row_id(k) for k in MEMBERS]:
            base = data[key][ix, :, :1]
            truth = data["truth"][ix, :, :1]
            for test in ("original", *labels):
                pred = data[key + ("_"+test if test != "original" else "")][ix, :, :1]
                # On a reversed velocity trajectory at t=0 latent fields are identical.
                np.testing.assert_allclose(truth, data["reversed_truth"][ix, :, :1])
                oracle = data["independent4_oracle" if test == "independent4"
                              else "oracle"][ix, :, :1]
                for endpoint, fun in [("point", lambda x: x), ("difference", pairs)]:
                    a, b, y = fun(pred), fun(base), fun(truth)
                    results.append(dict(template=template, model=key,
                        scale_km=scale, speed_kmh=18, test=test, endpoint=endpoint,
                        max_change=np.abs(a-b).max(), rms_change=np.sqrt(np.mean((a-b)**2)),
                        mse=np.mean((a-y)**2), delta_mse=np.mean((a-y)**2 - (b-y)**2),
                        excess_mse=np.mean((a-fun(oracle))**2) if test != "reverse" else ""))
    return results


def resample(n=REPS, draws=4096):
    """Resample trajectories within the fixed evaluation templates."""
    rng = np.random.default_rng(99375)
    w = np.concatenate([rng.multinomial(n, np.full(n, 1./n), size=draws)
                        for _ in TEMPLATES], axis=1)
    return w / (len(TEMPLATES)*n)


def primary(values, weights):
    """Paired max-t over both effects and their direct difference at both scales."""
    # [backbone, variant, seed, endpoint, track] averaged within track over conditions.
    diff = values[:, 1] - values[:, 0]
    rows = np.stack([diff[0], diff[1], diff[0] - diff[1]])
    tracks = rows.mean(1).reshape(6, -1)
    delta = tracks.mean(1)
    boot = weights @ tracks.T
    sd = boot.std(axis=0, ddof=1)
    z = np.abs(boot - delta) / np.maximum(sd, 1e-12)
    critical = float(np.quantile(z.max(axis=1), 0.95))
    stats = []
    for j, (name, target) in enumerate(product(
            ("attention_D-C", "111_D-C", "attention_D-C_minus_111_D-C"),
            ("point", "difference"))):
        seeds = rows[j//2, :, j%2].mean(1)
        lower, upper = delta[j] - critical*sd[j], delta[j] + critical*sd[j]
        stats.append(dict(contrast=name, endpoint=target, delta_mse=delta[j],
                          seed17=seeds[0], seed42=seeds[1], se=sd[j],
                          simultaneous_low=lower, simultaneous_high=upper,
                          critical=critical, support_benefit=(
                              int(upper < 0 and (seeds < 0).all()) if j < 4 else "")))
    return stats

def shift_with_coverage(panel, n):
    """D minus C for each backbone, conditional on distance, scale and track."""
    out = []
    for backbone in BACKBONES:
        arms = []
        for v in VARIANTS:
            err = [(pairs(panel[row_id((backbone, v, seed))][..., :1]
                          - panel["conditional"][..., :1]))[..., 0] ** 2
                   for seed in SEEDS]
            arms.append(np.mean(err, axis=0).reshape(len(SCALES), len(SPEEDS), n, 4).mean(1))
        out.append(arms[1] - arms[0])
    return np.stack(out)  # backbone, length, replicate, distance


def interaction(shift, weights):
    records = []
    delta = {}
    for geometry in NETWORKS:
        for gap in GAPS:
            delta[geometry, gap] = np.concatenate(
                [shift[k, geometry, gap] for k in TEMPLATES], axis=2)
    missing = {g: delta[g, "contiguous"] - delta[g, "dispersed"] for g in NETWORKS}
    for geometry in ("cluster", "thin"):
        y = missing[geometry] - missing["even"]
        for j, b in enumerate(BACKBONES):
            for k, length in enumerate(SCALES):
                vals = y[j, k]
                limits = np.quantile(weights @ vals, [0.025, 0.975], axis=0)
                for r, dist in enumerate(DISTANCE):
                    records.append(dict(network=geometry, backbone=b, scale_km=length,
                            separation_km=dist, separation_over_L=dist / length,
                            gap_change_even=missing["even"][j, k, :, r].mean(),
                            gap_change_alternative=missing[geometry][j, k, :, r].mean(),
                            interaction=vals[:, r].mean(),
                            exploratory_lower=limits[0, r], exploratory_upper=limits[1, r]))
    return records


def overview(panels):
    """Pool squared errors before taking roots. Average seed losses, not predictions."""
    keys = [row_id(k) for k in MEMBERS] + list(POST)
    stats = []
    for h in range(7):
        now = views(panels, slice(None), slice(h, h+1))
        for key in keys:
            for paired in (False, True):
                p, y = now[key], now["truth"]
                p0, y0 = panels[key][..., :1], panels["truth"][..., :1]
                if paired:
                    p, y, p0, y0 = map(pairs, (p, y, p0, y0))
                stats.append(dict(model=key, horizon=h,
                    endpoint="difference" if paired else "point",
                    **quality(now, key, paired),
                    posterior_variance=now["pair_variance" if paired else "point_variance"].mean(),
                    temporal_delta_rmse=np.sqrt(np.mean(((p-p0)-(y-y0))**2)),
                    persistence_rmse=np.sqrt(np.mean((p0-y)**2))))
    return stats


def table(path, rows):
    tmp = path.with_suffix(".tmp")
    if not rows:
        raise ValueError(f"empty result {path.name}")
    with tmp.open("w", encoding="utf8", newline="") as stream:
        csvout = csv.DictWriter(stream, fieldnames=list(rows[0]))
        csvout.writeheader()
        for row in rows:
            if any(not np.isfinite(x) for x in row.values() if not isinstance(x, str)):
                raise FloatingPointError(path.name)
            csvout.writerow(row)
    tmp.replace(path)


def aggregate(blocks, frozen, n=REPS):
    """Summaries and bootstrap from local per-trajectory predictions only."""
    by_template = []
    shift = {}
    conditions, frozen_stats, geometry_stats = [], [], []
    keys = [row_id(k) for k in MEMBERS] + list(POST) + [
        "truth", "noisy", "point_variance", "pair_variance"]
    pooled = []
    for k in TEMPLATES:
        matched = []
        for name, gap in [*product(NETWORKS, GAPS), ("even", "snapshot")]:
            grid = layout(k, name, gap)
            record = dict(template=k, network=name, gap=gap)
            geometry_stats.append(dict(**record, **geometry(grid)))
            panel = blocks[k, name, gap]
            assert len(panel["truth"]) == len(CELLS)*n
            cell_stats(conditions, record, panel, n)
            if gap == "snapshot":
                continue
            shift[k, name, gap] = shift_with_coverage(panel, n)
            pooled.append(panel)
            # Same n coefficient vectors in all repeated conditions.
            losses = loss_vectors(panel).reshape(2, 2, 2, 2, len(CELLS), n)
            matched.append(losses.mean(-2))
        by_template.append(np.mean(matched, axis=0))
        frozen_stats.extend(frozen_scores(frozen[k], k))
    weights = resample(n)
    effects = primary(np.concatenate(by_template, axis=-1), weights)
    combined = {key: np.concatenate([p[key] for p in pooled]) for key in keys}
    return {"primary": effects, "overview": overview(combined),
            "conditions": conditions, "geometry": geometry_stats,
            "interaction": interaction(shift, weights), "frozen": frozen_stats}


def evaluate():
    started = time.monotonic()
    models, weights = checkpoints()
    EVAL.mkdir(parents=True, exist_ok=True)
    lock_file(EVAL / "lock.json", dict(source=signature(), scores=sha(Path(__file__)),
                                       weights=weights, templates=list(TEMPLATES),
                                       reps=REPS, seed=98608, bootstrap_seed=99375))
    panels, frozen = {}, {}
    for k in TEMPLATES:
        latent = draw(np.random.default_rng([98608, k]), REPS)
        for name, gap in [*product(NETWORKS, GAPS), ("even", "snapshot")]:
            grid = layout(k, name, gap)
            path = EVAL / f"pred_{k}_{name}_{gap}.npz"
            panels[k, name, gap] = cache(path, lambda: panel(
                grid, observe_set(grid, latent), models, "cuda"))
            print(path.name, round(time.monotonic() - started, 2), flush=True)
            hardware_guard()
        primary_grid = layout(k, "even", "dispersed")
        frozen[k] = cache(EVAL / f"frozen_{k}.npz", lambda: frozen_panel(
            primary_grid, latent, models, "cuda", k))
    tables = aggregate(panels, frozen)
    outputs = {}
    for name, values in tables.items():
        path = EVAL / f"{name}.csv"
        table(path, values)
        outputs[name] = dict(rows=len(values), sha256=sha(path))
    print(json.dumps(tables["primary"], indent=2), flush=True)
    write(EVAL / "receipt.json", dict(seconds=time.monotonic()-started, outputs=outputs,
          peak_allocated=t.cuda.max_memory_allocated(), lock=sha(EVAL / "lock.json"),
          physical_trajectories=len(TEMPLATES)*REPS,
          paired_observation_cases=len(TEMPLATES)*REPS*len(NETWORKS)*len(GAPS)*len(CELLS),
          control_cases_excluded_from_primary=True))
