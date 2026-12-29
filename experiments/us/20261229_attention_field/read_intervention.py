"""Frozen history-read interventions. Run after all eight 26k fits, from root."""

import csv
import json
from pathlib import Path

import numpy as np
import torch as t

from real_models import ARMS, HERE, core, make_arm

DESIGN = HERE / "read_intervention.json"
CFG = json.loads(DESIGN.read_bytes())
OUT = HERE / "read_results"
PERIODS = {"now": slice(0, 1), "future": slice(1, 7)}


@t.no_grad()
def predict(net, args):
    """Return matched predictions in mm and restore even a failed intervention."""
    branch = net.history_read
    gate, variant = branch.gate.clone(), branch.variant
    assert not branch.capture and not branch.repeat_shared
    assert branch.swap is None and branch.duplicate is None and not net.training
    try:
        result = {"normal": net(*args)[0] * 45 + 80}
        if variant == "D":
            branch.variant = "C"
            result["remove_condition"] = net(*args)[0] * 45 + 80
            branch.variant = variant
        branch.gate.zero_()
        result["zero_gate"] = net(*args)[0] * 45 + 80
        return result
    finally:
        branch.variant = variant
        branch.gate.copy_(gate)


@t.no_grad()
def capture(net, args, result, valid):
    """Sufficient statistics by period. No reference or target records retained."""
    branch = net.history_read
    assert branch.variant == "D" and not branch.capture
    try:
        branch.capture = True
        original = net(*args)[0] * 45 + 80
        t.testing.assert_close(original, result["normal"], atol=0, rtol=0)
        idx, space, p = branch.last_indices, branch.last_space, branch.last_weights
        branch.variant = "C"
        shared = net(*args)[0] * 45 + 80
        t.testing.assert_close(shared, result["remove_condition"], atol=1e-3, rtol=0)
        assert t.equal(idx, branch.last_indices) and t.equal(space, branch.last_space)
        q = branch.last_weights
        raw = args[0].index_select(-1, args[0].size(-1) - 1 - branch.lags)
        allowed = args[3].unsqueeze(-1) & raw.isfinite()
        z = core.take(t.where(allowed, (raw - 80) / 45, 0.0), idx).unsqueeze(2)
        support = core.take(allowed, idx).unsqueeze(2)
        present = support.any(-1)
        for prob in (p, q):
            assert not prob.masked_select(~support).any()
            t.testing.assert_close(
                prob.sum(-1), present.expand_as(prob[..., 0]).float()
            )
        edges = valid.unsqueeze(-1) & present & (space.sum(-2) > 0)
        tv = 0.5 * (p - q).abs().sum(-1)
        scalar = ((p * z).sum(-1) - (q * z).sum(-1)) * 45
        out = result["normal"] - result["remove_condition"]
        explicit = original - shared
        numerical = shared - result["remove_condition"]
        totals = []
        for sl in PERIODS.values():
            mask = edges[:, :, sl]
            change = scalar[:, :, sl][mask].double()
            pred = out[..., sl][valid[..., sl]].double()
            totals.append(
                [
                    change.numel(),
                    float(tv[:, :, sl][mask].double().sum()),
                    float(change.square().sum()),
                    pred.numel(),
                    float(pred.square().sum()),
                    float(explicit[..., sl][valid[..., sl]].double().square().sum()),
                    float(numerical[..., sl][valid[..., sl]].double().square().sum()),
                ]
            )
        return np.asarray(totals)
    finally:
        branch.variant = "D"
        branch.capture = False
        for name in ("last_weights", "last_indices", "last_space"):
            if hasattr(branch, name):
                delattr(branch, name)


def summarize(expected, truth, preds, norm):
    """[layout,origin,station,lead]. Score observed entries and match masks."""
    valid = np.isfinite(truth)
    assert not np.isinf(truth).any()
    assert all(np.isfinite(v).all() and v.shape == truth.shape for v in preds.values())
    np.testing.assert_array_equal(preds["normal"] - truth, expected)
    n = valid.sum(1)

    def macro(errors):
        ss = np.nansum(errors.astype(np.float64) ** 2, axis=1)
        return np.nanmean(np.sqrt(ss / np.where(n > 0, n, np.nan)), axis=1).mean(0)

    normal = macro(expected)
    rows = []
    for mode, pred in preds.items():
        if mode == "normal":
            continue
        changed = macro(pred - truth)
        shift = pred.astype(float) - preds["normal"]
        for period, sl in PERIODS.items():
            delta = shift[..., sl][valid[..., sl]]
            rows.append(
                dict(
                    intervention=mode,
                    period=period,
                    records=delta.size,
                    gate_norm=norm,
                    normal_mm=normal[sl].mean(),
                    changed_mm=changed[sl].mean(),
                    delta_rmse_mm=(changed - normal)[sl].mean(),
                    prediction_rms_mm=np.sqrt(np.mean(delta**2)),
                )
            )
    return rows


def temporal_rows(totals):
    rows = []
    for period, (n, tv, sq, k, y, explicit, numerical) in zip(
        PERIODS, totals, strict=True
    ):
        assert n > 0 and k > 0 and 0 <= tv <= n
        rows.append(
            dict(
                period=period,
                edges=int(n),
                records=int(k),
                mean_tv=tv / n,
                scalar_rms_mm=np.sqrt(sq / n),
                prediction_rms_mm=np.sqrt(y / k),
                explicit_rms_mm=np.sqrt(explicit / k),
                cache_discrepancy_rms_mm=np.sqrt(numerical / k),
            )
        )
    return rows


@t.no_grad()
def evaluate(r, arm, seed):
    folder = r.DEST / f"{arm}_{seed}"
    net = make_arm(arm)
    net.load_state_dict(
        t.load(folder / "final.pt", map_location="cpu", weights_only=True)
    )
    net.cuda().eval()
    gate = net.history_read.gate.clone()
    obs = r.j.obs
    names = [name for name in obs.layouts if len(obs.sp["layouts"][name]) == 182]
    assert len(names) == 3 and len(obs.orig) == 180
    with np.load(folder / "errors.npz") as z:
        np.testing.assert_array_equal(z["origins"], obs.orig)
        np.testing.assert_array_equal(z["layouts"], obs.layouts)
        expected = z["errors"][[obs.layouts.index(k) for k in names]]
    assert expected.shape == (3, 180, 223, 7)
    assert (np.isfinite(expected).any(1).sum(1) == 211).all()
    all_batches, traces = [], []
    assert CFG["capture_first_origins_per_layout"] == 6
    for name in names:
        ids = obs.gpu(obs.sp["layouts"][name])
        assert np.isin(obs.sp["layouts"][name], obs.sp["fit"]).all()
        batches = []
        for j, h in enumerate(obs.gpu(obs.orig).split(6)):
            pos = h[:, None, None] - int(obs.hours[0])
            x = obs.read_history(pos, ids[:, None])
            args = (
                x,
                obs.g[ids].expand(len(h), -1, -1),
                obs.d.expand(len(h), -1, -1),
                t.ones_like(x[:, :, 0], dtype=t.bool),
                h,
            )
            result = predict(net, args)
            y = obs.gd[pos + obs.future].transpose(1, 3).squeeze(3)
            if j == 0 and arm.endswith("_D"):
                traces.append(capture(net, args, result, y.isfinite()))
            result["truth"] = y
            batches.append({k: v.cpu().numpy() for k, v in result.items()})
        all_batches.append(
            {k: np.concatenate([batch[k] for batch in batches]) for k in batches[0]}
        )
    panel = {k: np.stack([layout[k] for layout in all_batches]) for k in all_batches[0]}
    truth = panel.pop("truth")
    assert t.equal(net.history_read.gate, gate)
    rows = summarize(expected, truth, panel, float(gate.double().norm()))
    return rows, np.sum(traces, axis=0) if traces else None


def combine(first, second):
    result = []
    for a, b in zip(first, second, strict=True):
        for key in ("intervention", "period", "records"):
            assert a[key] == b[key]
        row = {
            k: (a[k] + b[k]) / 2 if k.endswith("_mm") or k == "gate_norm" else a[k]
            for k in a
        }
        row["records"] *= 2
        row["prediction_rms_mm"] = np.hypot(
            a["prediction_rms_mm"], b["prediction_rms_mm"]
        ) / np.sqrt(2)
        result.append(row)
    return result


def sources(r):
    schedules = r.verify_replay()
    path = r.DEST / "lock.json"
    lock = r.read(path)
    assert lock["sources"]["replay"] == r.sha(r.REPLAY)
    assert lock["sources"]["real_models.py"] == r.sha(HERE / "real_models.py")
    assert CFG["steps"] == r.N and CFG["seeds"] == r.SEEDS
    runs = {}
    for arm in ARMS:
        for seed in r.SEEDS:
            name = f"{arm}_{seed}"
            rec = r.validate_archive(r.DEST / name, r.N, r.sha(path))
            assert (rec["arm"], rec["seed"], rec["schedule"]) == (
                arm,
                seed,
                schedules[seed],
            )
            runs[name] = {k: rec[k] for k in ("weights", "dev")}
    return dict(
        lock=r.sha(path), runs=runs, design=r.sha(DESIGN), script=r.sha(Path(__file__))
    )


def main():
    base = HERE.parents[2] / "artifacts/ground_field_v2/attention_field/real"
    if not all(
        (base / f"{arm}_{s}" / "receipt.json").is_file()
        for arm in ARMS
        for s in CFG["seeds"]
    ):
        raise SystemExit("Waiting for all eight terminal fits.")
    import real_replay as r

    audit = sources(r)
    manifest = OUT / "audit.json"
    if manifest.exists():
        saved = r.read(manifest)
        assert saved["sources"] == audit and all(
            r.sha(OUT / k) == v for k, v in saved["files"].items()
        )
        return
    changes, temporal = [], []
    for arm in ARMS:
        rows, stats = [], []
        for seed in r.SEEDS:
            table, trace = evaluate(r, arm, seed)
            rows.append(table)
            changes.extend(dict(model=arm, seed=seed, **row) for row in table)
            if trace is not None:
                stats.append(trace)
                temporal.extend(
                    dict(model=arm, seed=seed, **row) for row in temporal_rows(trace)
                )
            print(arm, seed, "exact 2019 replay", table, flush=True)
        changes.extend(dict(model=arm, seed="both", **row) for row in combine(*rows))
        if stats:
            temporal.extend(
                dict(model=arm, seed="both", **row) for row in temporal_rows(sum(stats))
            )
    assert len(changes) == 36 and len(temporal) == 12
    OUT.mkdir(exist_ok=True)
    files = {}
    for filename, table in [("changes.csv", changes), ("temporal.csv", temporal)]:
        path = OUT / filename
        with path.open("w", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
        files[filename] = r.sha(path)
    r.write(manifest, dict(sources=audit, exact_replays=8, files=files))


if __name__ == "__main__":
    main()
