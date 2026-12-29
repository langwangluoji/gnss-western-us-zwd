"""Paired contrasts and frozen interventions for the neural experiments."""

import numpy as np
import pandas as pd
from fit_motion import BACKBONES, SEEDS, folder, verify
from panel_motion import PANELS, retrieve, CACHE
from predict_motion import members, stored, metadata
from world import HERE, OUT, difference, sha, write_json

DEST = HERE / "synthetic"


def primary(cases):
    """Resample whole templates including all dependent conditions."""
    series = []
    for b in BACKBONES:
        for outcome in ("point", "pair"):
            x = cases.query("backbone==@b and h==0").pivot_table(
                index="template",
                columns=["arm", "seed"],
                values=outcome,
                aggfunc="mean",
            )
            assert x.shape == (24, 6)
            for ref in ("unsigned", "native"):
                s = x["signed"].to_numpy()
                f = x[ref].to_numpy()
                assert tuple(x["signed"].columns) == tuple(x[ref].columns) == SEEDS
                series.append((b, outcome, ref, s - f, f.mean(), s.mean()))
    means = np.stack([z[3].mean(1) for z in series], 1)
    delta = means.mean(0)
    rng = np.random.default_rng(317991)
    draw = rng.integers(0, len(means), (4096, len(means)))
    shifts = means[draw].mean(1) - delta
    se = shifts.std(0, ddof=1)
    active = se > 1e-12
    cv = (
        np.quantile(np.max(abs(shifts[:, active] / se[active]), axis=1), 0.95)
        if active.any()
        else 0.0
    )
    rows = []
    for i, (b, outcome, ref, d, base, s) in enumerate(series):
        est = delta[i]
        lo, hi = est + np.array([-1.0, 1.0]) * cv * se[i]
        ds = d.mean(0)
        both = bool((ds < 0).all() and hi < 0 and active[i])
        rows.append(
            dict(
                backbone=b,
                output=outcome,
                control=ref,
                control_mse=base,
                signed_mse=s,
                delta17=ds[0],
                delta42=ds[1],
                effect=est,
                lo=lo,
                hi=hi,
                critical=cv,
                percent=-100 * est / base,
                concordant_supported=both,
                passes=both and -est >= 0.01 * base,
            )
        )
    return pd.DataFrame(rows)


def verify_runs():
    records = []
    native = {}
    aug = {}
    hashes = {}
    for b, arm, s in members():
        row = verify(folder(b, arm, s))
        assert row["train"] == hashes.setdefault(s, row["train"])
        assert row["initial_native"] == native.setdefault((b, s), row["initial_native"])
        if arm != "native":
            assert row["initial"] == aug.setdefault((b, s), row["initial"])
        records.append(row)
    return records


def mse(x):
    return np.mean(x * x, axis=(1, 2))


def headings(name, keys, b, arm, seed):
    label = "width" if name == "width" else "layout"
    data = pd.DataFrame(keys, columns=["shift", "template", label, "mask"])
    return data.assign(backbone=b, arm=arm, seed=seed)


def interval_diagnostics(hdr, y, r, h):
    err = y[..., h] - r["truth"][..., h]
    exc = y[..., h] - r["post"][..., h]
    near = exc[:, :, :2]
    now = hdr.assign(
        h=h,
        point=mse(exc),
        pair=mse(difference(exc[..., None]).squeeze(-1)),
        axial=mse(near),
        off=mse(exc[:, :, 2:]),
        latent=mse(err),
        off_latent=mse(err[:, :, 2:]),
        pair_latent=mse(difference(err[..., None]).squeeze(-1)),
        mae=np.abs(err).mean((1, 2)),
        bias=err.mean((1, 2)),
        p90=np.quantile(abs(err), 0.90, axis=(1, 2)),
        p95=np.quantile(abs(err), 0.95, axis=(1, 2)),
        macro=np.sqrt((err * err).mean(1)).mean(1),
        increment=mse(err - (y[..., 0] - r["truth"][..., 0])),
    )
    return now


def intervened(pred, r, values, hdr, h):
    """Exact additive mean path, no changes to hidden states or weights."""
    g = values["gate"].astype(float)
    unit = values["unit"][..., h].astype(float)
    ref = pred[..., h]
    even = values["even"][..., h].astype(float)
    odd = values["odd"][..., h].astype(float)
    p = 2 * r["p"] - 1
    true = r["sign"]
    delta = r["expert_delta"][..., h]
    post = r["post"][..., h]
    baseline = ref - post
    controls = {
        "zero": -odd,
        "reverse": -2 * odd,
        "remove": -odd - even,
        "posterior": p[..., None] * unit - odd,
        "sign": true[..., None] * unit - odd,
    }
    rows = []
    for control, diff in controls.items():
        e = baseline + diff
        effect = e**2 - baseline**2
        rows.append(
            hdr.assign(
                h=h,
                change=control,
                delta=effect.mean((1, 2)),
                off_delta=effect[:, :, 2:].mean((1, 2)),
                response2=mse(diff),
                latent=mse(ref + diff - r["truth"][..., h]),
            )
        )
    weighted = (0.5 * (g - p[..., None]) * delta) ** 2
    s = true[..., None] > 0
    gates = hdr.assign(
        h=h,
        correct_expert_regret=weighted.mean((1, 2)),
        off_regret=weighted[:, :, 2:].mean((1, 2)),
        accuracy=np.where(g == 0, 0.5, (g > 0) == s).mean((1, 2)),
        brier=mse(0.5 + 0.5 * g - s),
        rms_odd2=mse(odd),
        rms_even2=mse(even),
    )
    return pd.concat(rows), gates


def details(r, pred, hdr):
    """Primary-panel-only distance and pair diagnostics, with no support change."""
    row = []
    dist = np.linalg.norm(r["xy"][:, None] - r["query"][:, :, None], axis=-1)
    at0 = np.isfinite(r["obs"][:, 0, :, -1])
    closest = np.where(at0[:, None], dist, np.inf).min(-1)
    err = pred[..., 0] - r["post"][..., 0]
    for left, right in ((0, 25), (25, 75), (75, 150), (150, np.inf)):
        mask = (closest >= left) & (closest < right)
        row.append(
            hdr.assign(
                kind="nearest",
                value=left,
                n=mask.sum(1),
                loss_sum=(mask * (err**2).mean(1)).sum(1),
            )
        )
    pe = difference(err[..., None])[..., 0]
    for j in range(4):
        row.append(
            hdr.assign(
                kind="pair_index", value=j, n=1, loss_sum=(pe[:, :, j] ** 2).mean(1)
            )
        )
    return pd.concat(row)


def aggregate(name, r, keys):
    results, changes, gates, bins = [], [], [], []
    for b, arm, s in members():
        raw = stored(name, b, arm, s)
        pred = raw["pred"].astype(float)
        hdr = headings(name, keys, b, arm, s)
        assert pred.shape == r["post"].shape
        if name == "main":
            bins.append(details(r, pred, hdr))
        for h in range(7) if name == "main" else (0, 6):
            results.append(interval_diagnostics(hdr, pred, r, h))
            if arm == "signed" and h in (0, 6):
                d, g = intervened(pred, r, raw, hdr, h)
                changes.append(d)
                gates.append(g)
    frames = dict(
        scores=pd.concat(results), overrides=pd.concat(changes), gate=pd.concat(gates)
    )
    keys = [
        "backbone",
        "seed",
        "h",
        ("width" if name == "width" else "layout"),
        "shift",
    ]
    if name == "main":
        keys.append("mask")
        detail = (
            pd.concat(bins)
            .groupby(["backbone", "arm", "seed", "kind", "value"])[["n", "loss_sum"]]
            .sum()
        )
        detail["mean"] = detail.loss_sum / detail.n
        detail.to_csv(DEST / "distance.csv", float_format="%.12g")
    for k, df in frames.items():
        if not np.isfinite(df.select_dtypes("number")).all().all():
            raise ValueError(k)
        df.to_csv(
            OUT / "predictions" / f"{name}_{k}.csv", index=False, float_format="%.15g"
        )
        group = keys + ["arm"] + (["change"] if k == "overrides" else [])
        mean = df.drop(columns="template").groupby(group).mean(numeric_only=True)
        mean.to_csv(DEST / f"{name}_{k}.csv", float_format="%.12g")
    if name == "main":
        df = frames["scores"].query("h==0")
        by = ["template", "backbone", "arm", "seed"]
        paired = df.groupby(by, as_index=False)[["point", "pair"]].mean()
        paired.to_csv(DEST / "units.csv", index=False, float_format="%.17g")
        table = primary(df)
        table.to_csv(DEST / "primary.csv", index=False, float_format="%.14g")
        print(table.to_string(index=False), flush=True)


def main():
    runs = verify_runs()
    DEST.mkdir(exist_ok=True)
    write_json(DEST / "runs.json", runs)
    for panel in PANELS:
        keys, r = retrieve(panel)
        aggregate(panel, r, keys)
        del r
    files = {f.name: sha(f) for f in sorted(DEST.glob("*.csv"))}
    manifest = dict(
        sources={
            k: sha(HERE / k)
            for k in (
                "score_motion.py",
                "panel_motion.py",
                "predict_motion.py",
                "protocol.json",
                "architecture.json",
                "ambiguity_design.json",
            )
        },
        tables=files,
        runs=sha(DEST / "runs.json"),
        panels={k: sha(CACHE / f"{k}.json") for k in PANELS},
        inference={
            name: {
                p.stem: sha(p.with_suffix(".json"))
                for p, _ in (metadata(name, b, arm, s) for b, arm, s in members())
            }
            for name in PANELS
        },
    )
    write_json(DEST / "manifest.json", manifest)


if __name__ == "__main__":
    main()
