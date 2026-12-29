"""Paired scoring of the 2019 development experiment from saved prediction errors.

From the repository root, use python -B .../score_real.py --baselines first.
Without that flag this needs all twelve 26k receipts plus the exact replay audit.
No torch, model import, optimizer, forecast release or verification data.
"""
# ruff: noqa: E402
import argparse
import hashlib
import os
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "20261227_architecture_refinement"
original_path = sys.path.copy()
sys.path.insert(0, str(PRIOR))
import contrasts as spatial
import scores as base
from catalog import fit_directory
from domain import GF, digest, dump, immutable, read, table
from resampling import Blocks, ENDPOINTS, Macro, stats
sys.path[:] = original_path

WORK = GF / "attention_field/real"
OUT = HERE / "real_results"
DESIGN = read(HERE / "score_design.json")
MODELS = DESIGN["models"]
SEEDS = DESIGN["seeds"]
FAMILY = DESIGN["contrasts"]
TRAINING = ("protocol.json", "score_design.json", "real_design.json", "real_models.py",
            "real_replay.py", "real_train.py", "test_real_models.py")
EXTRA = {
    "nearest_dh_m": [100, 500, 1000],
    "nearest_age_h": [1, 3, 6, 12, 25],
    "missing24_h": [1, 6, 12, 24],
    "longest_gap24_h": [1, 3, 6, 12, 24],
    "reporting8": [1, 4, 7, 8],
    "reference_change6_mm": [5, 15],
}


def validate_error(path, ts, labels, valid, record):
    if digest(path) != record["dev"]:
        raise ValueError("Changed development errors")
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["origins"], ts)
        np.testing.assert_array_equal(archive["layouts"], labels)
        x = archive["errors"]
    if x.shape != (len(labels), *valid.shape) or np.isinf(x).any() or not (
        np.isfinite(x) == valid[None]
    ).all():
        raise ValueError("Incompatible development error support")
    return x


def load_errors(tag, seed, ts, labels, valid, receipts):
    original = tag in MODELS[:2]
    folder = fit_directory(tag, seed) if original else WORK / f"{tag}_{seed}"
    rec = read(folder / "receipt.json")
    if (rec["arm"], rec["seed"], rec["steps"]) != (tag, seed, DESIGN["steps"]):
        raise ValueError(f"Mismatched or pilot receipt in {folder.name}")
    if rec["lock"] != digest(folder.parent / "lock.json"):
        raise ValueError(f"Source mismatch in {folder.name}")
    if tag == "111" and (rec["replay_max_mm"] != 0 or rec["weights"] != rec["archive_weights"]):
        raise ValueError("Original graph replay changed")
    x = validate_error(folder / "errors.npz", ts, labels, valid, rec)
    keys = ("arm", "seed", "steps", "dev", "weights", "lock")
    if not original:
        keys += ("schedule", "initial")
    receipts[folder.name] = {k: rec[k] for k in keys}
    return x


def validate_replay(replay, receipts):
    expected = {f"{tag}_{seed}" for tag in MODELS[:2] for seed in SEEDS}
    if len(replay["controls"]) != len(expected):
        raise ValueError("Incomplete baseline replay")
    for control in replay["controls"]:
        key = f"{control['backbone']}_{control['seed']}"
        if key not in expected or not control["exact"] or control["max_mm"] != 0:
            raise ValueError(f"Invalid replay for {key}")
        expected.remove(key)
        if any(control[a] != receipts[key][b] for a, b in (("errors", "dev"), ("weights", "weights"))):
            raise ValueError(f"Replay artifact mismatch for {key}")


def validate_pairing(lock, replay, receipts):
    if lock["seeds"] != SEEDS or lock["steps"] != DESIGN["steps"]:
        raise ValueError("Training design mismatch")
    sources = {f: digest(HERE / f) for f in TRAINING}
    sources.update(replay=digest(WORK / "replay.json"), core=replay["core"])
    if any(lock["sources"][k] != v for k, v in sources.items()):
        raise ValueError("Training inputs changed")
    for control in replay["controls"]:
        base, seed = control["backbone"], control["seed"]
        schedule = lock["schedules"][str(seed)]
        if control["schedule"] != schedule:
            raise ValueError("Control sampling mismatch")
        initial = lock["starts"][f"{base}_{seed}"]["augmented"]
        for variant in ("C", "D"):
            rec = receipts[f"{base}_{variant}_{seed}"]
            if rec["schedule"] != schedule or rec["initial"] != initial:
                raise ValueError("Unpaired training")


def availability(reports):
    """Lag 0 first. Age 25 means no report in [0,24], gaps exclude hour zero."""
    if reports.shape[-1] != 25 or reports.dtype != np.bool_:
        raise ValueError("Expected a binary 25-hour report mask")
    age = np.where(reports.any(-1), reports.argmax(-1), 25)
    present = reports[..., 1:]
    hour = np.arange(1, 25)
    last = np.maximum.accumulate(np.where(present, hour, 0), axis=-1)
    return age, (~present).sum(-1), (hour - last).max(-1)


def additional_bins(ts, q, labels):
    """Fixed nearest groups including current outages. No target labels in strata."""
    split = read(base.CONTRACT)["split"]
    start = int(np.load(base.DATA / "hours.npy", mmap_mode="r")[0])
    if ts.min() - 24 < start or ts.max() + 6 >= 438288:
        raise ValueError("Reference observation out of bounds")
    train = np.load(base.DATA / "train.npy", mmap_mode="r")
    with np.load(base.DATA / "geometry.npz") as d:
        g, groups = d["train"], d["train_groups"]
    for name in labels:
        ids = np.asarray(split["layouts"][name])
        if not np.isin(ids, split["fit"]).all():
            raise ValueError("Unexpected reference code")
        ids = ids[np.argsort(groups[ids], kind="stable")]
        starts = np.r_[0, np.flatnonzero(np.diff(groups[ids])) + 1]
        d = np.linalg.norm(q[:, None, :2].astype(float) - g[ids, :2], axis=-1)
        nearest = np.argsort(np.minimum.reduceat(d, starts, axis=1), axis=1, kind="stable")[:, :8]
        z = train[ts[:, None, None] - start - np.arange(25), ids[:, None], 0]
        ok = np.logical_or.reduceat(np.isfinite(z), starts, axis=1)
        age, missing, gap = availability(ok[:, nearest[:, 0]])
        variability = np.nanmedian(np.abs(z[:, :, 0] - z[:, :, 6]), axis=1)
        fields = dict(
            nearest_dh_m=np.abs(q[:, 2] - g[ids[d.argmin(1)], 2]) * 3000,
            nearest_age_h=age, missing24_h=missing, longest_gap24_h=gap,
            reporting8=ok[:, nearest, 0].sum(-1),
            reference_change6_mm=variability[:, None],
        )
        yield {k: np.where(np.isfinite(v), np.digitize(v, EXTRA[k]), -1) for k, v in fields.items()}


def changes(e, y):
    """Same records for initial, forecast, change and own persistence errors."""
    e, y = np.asarray(e, float), np.asarray(y, float)
    for lead in range(1, 7):
        mask = np.isfinite(y[..., 0]) & np.isfinite(y[..., lead])
        e0, eh = e[..., 0], e[..., lead]
        change = y[..., lead] - y[..., 0]
        errors = np.stack((e0, eh, eh - e0, e0 - change))
        n = mask.sum(0)
        sq = np.where(mask, errors, 0) ** 2
        rmse = np.sqrt(sq.sum(1)[:, n > 0] / n[n > 0]).mean(-1)
        yield dict(lead=lead, n=mask.sum(), stations=(n > 0).sum(),
                   initial=rmse[0], forecast=rmse[1], change=rmse[2], persistence=rmse[3],
                   vs_persistence=rmse[1] - rmse[3])


def contrasts(scores):
    return {k: sum(a * scores[m] for m, a in coeff.items()) for k, coeff in FAMILY.items()}


def intervals(draws, by_seed, simultaneous):
    delta = contrasts(draws)
    family = list(delta) if simultaneous else []
    # A collapsed gate can produce identical errors. In that case the contrast
    # has no estimable standardized interval and cannot pass the support test.
    active = [k for k in family if np.ptp(delta[k][1:]) > 0]
    frame = stats(delta, simultaneous=active)
    if family and not active:
        frame[["critical", "sim_lo", "sim_hi"]] = np.nan
    for seed in SEEDS:
        frame[f"delta{seed}"] = frame.name.map(contrasts(by_seed[seed]))
    return frame


def score_ci(boot, means):
    rows = []
    index = means[means.density == 20].set_index("model")
    for j, metric in enumerate(ENDPOINTS):
        by_seed = {s: index[f"{metric}{s}"].to_dict() for s in SEEDS}
        for mode, sampling in enumerate(("two_way", "time")):
            draws = {m: a[:, mode, j] for m, a in boot.items()}
            row = intervals(draws, by_seed, j == 0 and mode == 0)
            rows.append(row.assign(endpoint=metric, sampling=sampling, density=20))
    return pd.concat(rows, ignore_index=True)


def decisions(ci, means):
    current = ci[(ci.endpoint == "now") & (ci.sampling == "two_way")].set_index("name")
    future = ci[(ci.endpoint == "future") & (ci.sampling == "two_way")].set_index("name")
    values = means[means.density == 20].set_index("model").now
    gates = DESIGN["adoption"]

    def supported(name):
        row = current.loc[name]
        return bool(row.sim_hi < 0 and all(row[f"delta{s}"] < 0 for s in SEEDS))

    replication, eligible = {}, []
    for backbone in MODELS[:2]:
        arm = backbone + "_D"
        replication[backbone] = supported(arm + "-" + backbone + "_C")
        key = arm + "-111"
        if (supported(key) and current.loc[key, "estimate"] <= -gates["now_gain_min_mm"]
                and future.loc[key, "estimate"] <= gates["future_cost_max_mm"]):
            eligible.append(arm)
    return dict(replication=replication, both=all(replication.values()), eligible=eligible,
                selected=min(eligible, key=values.get, default="111"))


def member_means(detail):
    per_seed = detail.drop(columns="layout").groupby(["model", "density", "seed"]).mean()
    means = per_seed.groupby(["model", "density"]).mean()
    for seed in SEEDS:
        for metric in ENDPOINTS:
            means[f"{metric}{seed}"] = per_seed.xs(seed, level="seed")[metric]
    return means.reset_index()


def group_means(rows):
    """Each row describes one seed-layout stratum; n and sites repeat across seeds."""
    frame = pd.DataFrame(rows)
    keys = ["model", "density", "group", "bin"]
    grouped = frame.groupby(keys, as_index=False).agg(
        n_sum=("n", "sum"), min_sites=("sites", "min"), max_sites=("sites", "max"),
        layouts=("layout", "nunique"), macro=("macro", "mean"))
    # Count records once per layout. The same observation can occur across layouts.
    grouped["records"] = grouped.pop("n_sum") // len(SEEDS)
    return grouped


def verify_baselines(detail, draws):
    keys = ["model", "layout", "seed"]
    described = pd.read_csv(base.FIELD / "development_detail.csv", dtype={"model": str})
    a, b = [df[df.model.isin(MODELS[:2])].set_index(keys).sort_index() for df in (detail, described)]
    np.testing.assert_array_equal(a.index.to_numpy(), b.index.to_numpy())
    np.testing.assert_allclose(a[ENDPOINTS], b[ENDPOINTS], atol=1e-8, rtol=0)
    old = pd.read_csv(base.FIELD / "development_ci.csv")
    old = old.query("name == '111-attention' and endpoint == 'now' and sampling == 'two_way'").iloc[0]
    delta = (draws["111"] - draws["attention"])[:, 0, 0]
    new = stats({"111-attention": delta}).iloc[0]
    cols = ["estimate", "se", "lo", "hi"]
    np.testing.assert_allclose(old[cols].astype(float), new[cols].astype(float), atol=1e-9, rtol=0)


def spatial_tables(ts, q, truth, valid, labels, density, residuals):
    month = ts.astype("datetime64[h]").astype("datetime64[M]")
    obs = np.where(valid, truth, np.nan).astype(float)
    order = [(s, label) for s in SEEDS for label, n in zip(labels, density) if n == 182]
    seeds, keys = zip(*order, (0, "pooled"))
    pairs, spectra, draws = [], [], {}
    for model, errors in residuals.items():
        fields = np.concatenate((obs[None], obs + np.stack(errors)))
        rows, draws[model], cells = spatial.pair_scores(ts, q, fields, month)
        for row in rows:
            pairs.append(row.assign(model=model, seed=seeds, layout=keys))
        for center, band_scores in spatial.spectrum_scores(q, fields, month).items():
            for band, values in zip(spatial.BANDS, band_scores):
                scores = np.vstack([values, values.mean(0)])
                row = pd.DataFrame(scores, columns=["truth", "prediction", "mse"])
                spectra.append(row.assign(model=model, seed=seeds, layout=keys, center=center, band=band))
    pair = spatial.differences(pairs, ["lo", "hi", "scale"], "rmse")
    power = spatial.differences(spectra, ["center", "band"], "mse")
    spatial.verify_history(pair, power)
    pair["amplitude_ratio"] = np.sqrt(pair.semivariance_ratio)
    pair["alignment"] = (2 * (pair.obs_gamma + pair.mean_gamma) - pair.rmse**2) / (
        4 * np.sqrt(pair.obs_gamma * pair.mean_gamma).replace(0, np.nan))
    return pair, power, draws, cells


def evaluate(controls_only=False):
    if not __debug__:
        raise RuntimeError("Run without Python optimization. Historical readers use assertions.")
    ts, q, y, labels, keep, valid, counts = spatial.panel()
    stamp = hashlib.sha256(b"".join(np.ascontiguousarray(x).tobytes()
                                  for x in (ts, q, keep, valid, y))).hexdigest()
    if stamp != read(spatial.OLD / "spatial/inputs.json")["panel"]:
        raise ValueError("Historical physical-group panel changed")
    with np.load(base.DATA / "geometry.npz") as geo:
        all_q = geo["dev"]
    observed = np.isfinite(y)
    np.testing.assert_array_equal(observed.any(0).sum(0), np.full(7, 211))
    groups = pd.read_csv(base.DATA / "split.csv").query("role == 'dev'").physical_group.to_numpy()
    u, v = np.triu_indices(len(all_q), 1)
    selected = (groups[u] != groups[v]) & (np.linalg.norm(all_q[u, :2] - all_q[v, :2], axis=1) <= .15)
    pairs = u[selected], v[selected]
    strata = [a | b for a, b in zip(base.bins(ts, all_q, labels), additional_bins(ts, all_q, labels))]
    block = Blocks(ts, all_q, **{k: DESIGN["bootstrap"][k] for k in ("days", "km", "draws", "seed")})
    macro = Macro(block, observed, 1)
    receipts, draws, residuals = {}, {}, {}
    records, evolution, groups = [], [], []
    for tag in (MODELS[:2] if controls_only else MODELS):
        boot, residuals[tag] = [], []
        for seed in SEEDS:
            errors = load_errors(tag, seed, ts, labels, observed, receipts)
            for n, label, e, row, bins in zip(counts, labels, errors, base.direct(errors), strata, strict=True):
                hdr = dict(model=tag, layout=label, density=round(n / 908 * 100), seed=seed)
                records.append({**hdr, **dict(zip(ENDPOINTS, row)), **base.details(e.astype(float), pairs)})
                evolution.extend({**hdr, **r} for r in changes(e, y))
                groups.extend({**hdr, **r} for r in base.strata(e[..., 0], bins))
                if n == DESIGN["primary_count"]:
                    stat = macro.evaluate(e)[:, :, 0]
                    np.testing.assert_allclose(stat[0, 0], row, atol=1e-9, rtol=0)
                    boot.append(stat)
                    residuals[tag].append(e[:, keep, 0].copy())
        draws[tag] = np.mean(boot, axis=0)
        print(tag, np.round(draws[tag][0, 0], 6), flush=True)

    detail = pd.DataFrame(records)
    verify_baselines(detail, draws)
    means = member_means(detail)
    pair, power, near, cells = spatial_tables(ts, q, y[:, keep, 0], valid, labels, counts, residuals)
    within = pair.query("hi == 25 and scale == 'centred' and layout == 'pooled'")
    print(within.query("seed == 0")[["model", "pairs", "records", "rmse", "alignment"]].to_string(index=False))
    if controls_only:
        if (WORK / "replay.json").is_file():
            validate_replay(read(WORK / "replay.json"), receipts)
            print("Exact GPU replay recorded for all four historical controls.")
        print("Both original 26k error panels match published 2019 scores. No outputs written.")
        return
    replay = read(WORK / "replay.json")
    validate_replay(replay, receipts)
    validate_pairing(read(WORK / "lock.json"), replay, receipts)
    ci = score_ci(draws, means)
    by_seed = {s: within[within.seed == s].set_index("model").rmse.to_dict() for s in SEEDS}
    near_ci = intervals(near, by_seed, True)
    near_ci["change_pct"] = near_ci.apply(
        lambda r: 100 * r.estimate / near[r["name"].split("-")[1]][0]
        if r["name"] != "interaction" else np.nan, axis=1)
    result = decisions(ci, means)
    # Only aggregate RMSE draws, without station codes, dates or target arrays.
    samples = pd.DataFrame({**{k: a[:, 0, 0] for k, a in draws.items()},
                            **{"near_" + k: a for k, a in near.items()}})
    tables = dict(detail=detail, means=means, strata=group_means(groups), temporal=pd.DataFrame(evolution),
                  ci=ci, contrast_pairs=pair, contrast_spectrum=power, contrast_intervals=near_ci, draws=samples)
    for name, frame in tables.items():
        path = OUT / f"{name}.csv"
        if name == "draws":
            # Preserve precision for standardized contrasts near zero.
            immutable(path, frame.to_csv(index=False, lineterminator="\n", float_format="%.17g").encode())
        else:
            table(path, frame)
    code = [HERE / f for f in (*TRAINING, "score_real.py")]
    code += [PRIOR / f for f in ("scores.py", "contrasts.py")]
    code += [base.FIELD / f for f in ("resampling.py", "dev_statistics.py", "catalog.py", "domain.py",
                                      "development_detail.csv", "development_ci.csv")]
    code += [spatial.OLD / f for f in ("spatial/inputs.json", "spatial/paired.py", "spatial/plan.json",
                                       "spatial/increments.csv", "spectrum/spectrum.py", "spectrum/bands.csv")]
    dump(OUT / "scores.json", dict(
        panel=stamp, data=digest(base.CONTRACT), replay=digest(WORK / "replay.json"), receipts=receipts,
        limits=base.EDGES | EXTRA, blocks=block.records(), midpoint_cells=cells, decisions=result,
        sources={f.relative_to(HERE.parent).as_posix(): digest(f) for f in code},
        tables={name: digest(OUT / f"{name}.csv") for name in tables},
        units="mm except squared units for spectrum and semivariance. Density is a percent.",
        strata="Equal members and nonempty layouts. Count reports once per layout. Left-closed bins "
               "indexed from 0, -1 missing. Current age=25 for no report in 25 h. Missing counts and "
               "longest run use 24 preceding hours for the closest scheduled physical group. "
               "Variability is the median absolute 6 h difference over jointly observed reference codes.",
        bootstrap="draws.csv row 0 is observed. near_ columns use pair midpoint resampling. "
                  "Separate simultaneous families for current point and near-pair scores.",
        evidence="Previously examined 2019 development, conditional on fitted seeds and layouts."
    ))
    print(ci.query("sampling == 'two_way' and endpoint == 'now'").to_string(index=False))
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baselines", action="store_true", help="recompute controls on CPU, write nothing")
    evaluate(parser.parse_args().baselines)
