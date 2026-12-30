"""Recompute 111 from archived development errors without model or checkpoint access."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GF = ROOT / "artifacts/ground_field_v2"
DATA = GF / "data_v1"
FIT = GF / "field_learning/fit"
PUBLIC = HERE.parent / "20261230_motion_attention/real_results"
ROLES = HERE.parent / "20261212_publication_package1/data_roles.csv"
CONTRACT = GF / "tongji_v3/formal_01/contract.json"
SEEDS = (17, 42)
H0, DEV0, END = (int(np.datetime64(date, "h").astype(int)) for date in
                 ("2016-01-01", "2019-01-01", "2020-01-01"))


def check(ok, what):
    if not ok:
        raise ValueError(what)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def array_digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def allowed_groups(allowed, lines):
    """Project the public station-role index onto preauthorized keys only."""
    groups = {}
    for line in lines:
        code = line.partition(",")[0]
        if code not in allowed:
            continue
        name, group, role, year = line.strip().split(",")
        check((role, year) == allowed[name] and name not in groups, "role or duplicate")
        groups[name] = int(group)
    check(set(groups) == set(allowed), "missing approved sites")
    return groups


def site_macro(errors, groups):
    """Errors are [issue, site]. Average squared errors within group-hour first."""
    check(errors.ndim == 2 and errors.shape[1] == len(groups), "shape")
    check(not np.isinf(errors).any(), "infinite error")
    columns = (np.asarray(groups)[:, None] == np.unique(groups)[None, :]).astype(float)
    counts = np.isfinite(errors) @ columns
    mse = (np.nan_to_num(errors).astype(float)**2 @ columns) / np.maximum(counts, 1)
    n = (counts > 0).sum(0)
    check((n > 0).any(), "no valid site")
    return dict(rmse_mm=float(np.sqrt(mse.sum(0)[n > 0]/n[n > 0]).mean()),
                sites=int((n > 0).sum()), pairs=int(n.sum()),
                co_observed=int((counts > 1).sum()))


def check_schedule(context, query, issues, groups, fit):
    check(context.shape == (len(issues), len(groups)) and context.dtype == bool and
          query.shape[0] == len(issues), "draws")
    check(issues.min() >= H0 + 167 and issues.max() + 6 < DEV0, "training endpoints")
    check(np.isin(query, fit).all() and
          not context[:, ~np.isin(np.arange(len(groups)), fit)].any(), "outside fit")
    # Audit before any 100-km removal, which can only shrink the reference set.
    check(not np.take_along_axis(context, query, axis=1).any(), "same code")
    ids, size = np.unique(groups, return_counts=True)
    for group in ids[size > 1]:
        selected = context[:, groups == group].any(1)
        check(not (selected & (groups[query] == group).any(1)).any(), "same group")
    return int((issues < H0 + 336).sum())


def audit():
    lock_file = FIT / "lock.json"
    lock = json.loads(lock_file.read_bytes())
    published = json.loads((PUBLIC / "scores.json").read_bytes())["receipts"]
    files = {}
    lock_hash = digest(lock_file)
    for seed in SEEDS:
        check(published[f"111_{seed}"]["lock"] == lock_hash, "unmatched fit lock")

    def matching(path):
        key = path.relative_to(ROOT).as_posix()
        files[key] = digest(path)
        check(files[key] == lock["inputs"][key], key)
        return path

    for name in ("20261225_field_learning/experiment.py", "20261217_v48_joint/joint.py",
                 "20261216_v40_evolution/observations.py", "20261215_v37_dynamics/run.py"):
        matching(HERE.parent / name)
    hours = np.load(matching(DATA / "hours.npy"), allow_pickle=False)
    np.testing.assert_array_equal(hours, np.arange(H0, END))
    cfg = json.loads(matching(CONTRACT).read_bytes())
    times = np.asarray(cfg["origins"])
    check(len(np.unique(times)) == len(times) == 180 and
          times.min() >= DEV0 and times.max()+6 < END, "development origins")
    idx = times-H0
    fit = np.array(cfg["split"]["fit"])
    check(len(fit) == len(set(fit)) == 908 and fit.min() >= 0 and fit.max() < 1028,
          "training codes")
    with np.load(DATA / "geometry.npz", allow_pickle=False) as ge:
        # Explicit member names only. No other ZIP payload is opened or hashed.
        names = ge["train_ids"][fit]
        dev = ge["dev_ids"]
        groups = ge["train_groups"]
        xy, q = ge["train"][fit, :2].astype(float), ge["dev"][:, :2].astype(float)
    check(len(set(names)) == 908 and len(set(dev)) == len(dev) == 223 and
          set(names).isdisjoint(dev), "station overlap")
    allowed = dict.fromkeys(names, ("mean_fit_and_conditions", "2016-2018"))
    allowed.update(dict.fromkeys(dev, ("development", "2019")))
    with ROLES.open(encoding="utf-8-sig") as f:
        lookup = allowed_groups(allowed, f)
    np.testing.assert_array_equal(groups[fit], [lookup[s] for s in names])
    dg = np.array([lookup[s] for s in dev])
    check(len(set(groups[fit])) == 891 and set(groups[fit]).isdisjoint(dg),
          "physical groups")
    tiles = lambda a: set(map(tuple, np.floor(a*10).astype(int)))
    check(tiles(xy).isdisjoint(tiles(q)), "100-km blocks")
    nearest = np.linalg.norm(xy[:, None]-q[None], axis=-1).min()*1000

    train = np.load(DATA / "train.npy", mmap_mode="r", allow_pickle=False)
    obs = np.load(DATA / "dev.npy", mmap_mode="r", allow_pickle=False)
    check(train.shape == (len(hours), 1028, 3) and obs.shape == (len(hours), 223, 3),
          "unexpected arrays")
    # TROWET only, in mm. No calibration columns, no temperature or pressure.
    early = train[:DEV0-H0, fit, 0]
    valid = np.isfinite(early)
    populated = valid.any(0)
    truth = obs[idx[:, None]+np.arange(7), :, 0].transpose(0, 2, 1)
    support = np.isfinite(truth)
    check((support.any(0).sum(0) == 211).all() and support[..., 0].sum() == 33214,
          "development support")
    summary = dict(fit_registered=908, fit_groups=len(set(groups[fit])),
                   fit_observed=int(populated.sum()), fit_observed_groups=len(set(groups[fit][populated])),
                   fit_hours=len(early), fit_fraction=float(valid.mean()),
                   dev_registered=len(dev), dev_groups=len(set(dg)),
                   dev_observed=int(support[..., 0].any(0).sum()),
                   dev_observed_groups=len(set(dg[support[..., 0].any(0)])),
                   origin_count=len(times), valid_by_lead=support.sum((0, 1)).tolist(),
                   min_fit_to_dev_km=float(nearest), shared_100km_tiles=0,
                   shared_physical_groups=0)
    views = dict(fit_zwd=array_digest(early), dev_zwd=array_digest(truth),
                 fit_group=array_digest(groups[fit]), dev_group=array_digest(dg),
                 fit_ids=array_digest(names), dev_ids=array_digest(dev))
    del early, valid
    labels = list(cfg["split"]["layouts"])
    ref_audit = {}
    for tag in labels:
        if not tag.endswith("_0.2"):
            continue
        r = np.asarray(cfg["split"]["layouts"][tag])
        check(len(r) == len(set(r)) == 182 and np.isin(r, fit).all(), "reference set")
        window = train[idx[:, None, None] - np.arange(337)[None, :, None], r, 0]
        views[tag] = array_digest(window)
        available = np.isfinite(window)
        now = available[:, 0].sum(1)
        ref_audit[tag] = dict(codes=len(r), groups=len(set(groups[r])),
                              reports_min=int(now.min()), reports_median=float(np.median(now)),
                              reports_max=int(now.max()), current_fraction=float(available[:, 0].mean()),
                              window_fraction=float(available.mean()),
                              adjacent_fraction=float((available[:, 0] & available[:, 1]).mean()))
    check(len(ref_audit) == 3, "layouts")
    schedules, rows = {}, []
    with (PUBLIC / "detail.csv").open(encoding="utf-8-sig") as f:
        panel = {(int(r["seed"]), r["layout"]): r for r in csv.DictReader(f)
                 if r["model"] == "111" and r["density"] == "20"}
    for seed in SEEDS:
        with np.load(matching(GF / f"refinement_v4_backbone/samples_{seed}.npz"),
                     allow_pickle=False) as sample:
            c, a, t = [sample[key][:52000] for key in ("context", "query", "issues")]
        check(a.shape == (52000, 64), "training queries")
        padding = check_schedule(c, a, t, groups, fit)
        num_empty = 0
        current_empty = 0
        for start in range(0, len(a), 1024):
            sl = slice(start, start+1024)
            true = np.isfinite(train[t[sl, None, None]-H0+np.arange(7), a[sl, :, None], 0])
            num_empty += int((~true.any((1, 2))).sum())
            current_empty += int((~true[:, :, 0].any(1)).sum())
        schedules[str(seed)] = dict(draws=len(a), prefix_padding=padding,
                                    no_current_target=current_empty,
                                    no_target_in_0_to_6h=num_empty, same_group_leaks=0)
        del c, a, t
        path = FIT / f"111_{seed}/errors.npz"
        rec = published[f"111_{seed}"]
        check(rec["steps"] == 26000 and rec["dev"] == digest(path), "development errors")
        files[path.relative_to(ROOT).as_posix()] = rec["dev"]
        with np.load(path, allow_pickle=False) as arch:
            np.testing.assert_array_equal(arch["origins"], times)
            np.testing.assert_array_equal(arch["layouts"], labels)
            errors = arch["errors"]
        check(errors.shape == (9, 180, 223, 7) and
              (np.isfinite(errors) == support[None]).all(), "unpaired mask")
        for tag in ref_audit:
            e = errors[labels.index(tag)]
            code = [site_macro(e[:, :, lead], dev)["rmse_mm"] for lead in range(7)]
            for key, value in zip(["now"] + [f"h{i}" for i in range(1, 7)], code, strict=True):
                np.testing.assert_allclose(value, float(panel[seed, tag][key]), rtol=0, atol=1e-8)
            physical = site_macro(e[..., 0], dg)
            rows.append(dict(seed=seed, layout=tag, code_mm=code[0], future_mm=float(np.mean(code[1:])),
                             group_mm=physical["rmse_mm"], group_hours=physical["pairs"],
                             concurrent_codes_group_hours=physical["co_observed"]))
    mean = {k: float(np.mean([row[k] for row in rows]))
            for k in ("code_mm", "group_mm", "future_mm")}
    np.testing.assert_allclose(mean["code_mm"], 9.35685416274, atol=1e-9, rtol=0)
    return dict(scope="Western US 2016-18 fit / 2019 exposed development. TROWET only.",
                source_lock=lock_hash, approved_inputs=files, view_sha256=views, coverage=summary,
                training=schedules, references=ref_audit, scores=rows, mean=mean)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = audit()
    target = HERE / "gnss/summary.json"
    if args.write:
        target.parent.mkdir(exist_ok=True)
        target.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
    check(json.loads(target.read_bytes()) == result, "diagnostic changed")
    print(result["coverage"], result["training"], result["mean"])
