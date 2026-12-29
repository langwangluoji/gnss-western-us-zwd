"""Frozen 2019 marginal scores. Run from the repository root after all fits.

The replay environment is imported only by main. The scoring functions work
on CPU with synthetic arrays and never require the observational archive.
"""

import csv
import io
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri

HERE = Path(__file__).resolve().parent
DESIGN = HERE / "calibration_design.json"
CFG = json.loads(DESIGN.read_bytes())
OUT = HERE / "calibration_results"
MODELS, SEEDS = CFG["models"], CFG["seeds"]
EDGES = (*CFG["sigma_edges_mm"], np.inf)
PERIODS = {
    "now": slice(0, 1),
    **{f"h{h}": slice(h, h + 1) for h in range(1, 7)},
    "future": slice(1, 7),
}
QUANTILES = {p: ndtri(0.5 + p / 200) for p in (50, 90, 95)}


def metrics(error, sigma):
    """Univariate Gaussian marginals in mm. e is forecast minus observation."""
    e = np.asarray(error, dtype=np.float64)
    s = np.asarray(sigma, dtype=np.float64)
    if (
        e.shape != s.shape
        or not np.isfinite(e).all()
        or not np.isfinite(s).all()
        or (s <= 0).any()
    ):
        raise ValueError("Expected matched finite errors and positive scales")
    if not e.size:
        raise ValueError("No records to score")
    z = e / s
    pdf = np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
    crps = s * (z * (2 * ndtr(z) - 1) + 2 * pdf - 1 / np.sqrt(np.pi))
    nll = np.log(s) + 0.5 * (np.log(2 * np.pi) + z**2)
    return dict(
        records=e.size,
        sigma_mean_mm=s.mean(),
        sigma_rms_mm=np.sqrt(np.mean(s**2)),
        bias_mm=e.mean(),
        rmse_mm=np.sqrt(np.mean(e**2)),
        z_mean=z.mean(),
        z_sd=z.std(ddof=0),
        z_rms=np.sqrt(np.mean(z**2)),
        **{f"coverage{p}": (np.abs(z) <= c).mean() for p, c in QUANTILES.items()},
        crps_mm=crps.mean(),
        nll_nats=nll.mean(),
    )


def summarize(model, errors, scales):
    """[seed, layout, origin, code, lead]. Weight each observed entry once."""
    e, s = np.asarray(errors), np.asarray(scales)
    if e.ndim != 5 or e.shape[:2] != (2, 3) or e.shape[-1] != 7 or e.shape != s.shape:
        raise ValueError("Mismatched replay dimensions")
    ok = np.isfinite(e)
    if np.isinf(e).any() or not (ok == ok[0, 0]).all():
        raise ValueError("Different observation masks")
    summaries, bins = [], []
    for period, sl in PERIODS.items():
        valid = ok[0, 0, ..., sl]
        if not valid.any():
            raise ValueError("Empty development lead")
        err, std = e[..., sl][:, :, valid], s[..., sl][:, :, valid]
        pooled = metrics(err, std)
        for seed, scores in (
            (SEEDS[0], metrics(err[0], std[0])),
            (SEEDS[1], metrics(err[1], std[1])),
            ("both", pooled),
        ):
            summaries.append(
                dict(
                    model=model,
                    seed=seed,
                    period=period,
                    cases=int(valid.sum()),
                    **scores,
                )
            )
        if period in ("now", "future"):
            blank = dict.fromkeys(pooled)
            blank["records"] = 0
            for lo, hi in zip(EDGES, EDGES[1:]):
                take = (std >= lo) & (std < hi)
                scores = metrics(err[take], std[take]) if take.any() else blank
                bins.append(
                    dict(
                        model=model,
                        seed="both",
                        period=period,
                        sigma_lo_mm=lo,
                        sigma_hi_mm=hi,
                        **scores,
                    )
                )
    return summaries, bins


def predict(net, args):
    """Only the mean is normalized. The final marginal scale is already in mm."""
    if net.training:
        raise ValueError("Expected frozen evaluation mode")
    mu, _, (sigma, _, _) = net(*args)
    return mu * 45 + 80, sigma


def check_batch(mean, sigma, truth, archived):
    if (
        mean.shape != truth.shape
        or mean.shape != sigma.shape
        or mean.shape != archived.shape
    ):
        raise ValueError("Incompatible batch dimensions")
    if np.isinf(truth).any() or not np.isfinite(mean).all():
        raise ValueError("Invalid replay mean or observation")
    if not np.isfinite(sigma).all() or (sigma <= 0).any():
        raise ValueError("Invalid final marginal scale")
    np.testing.assert_array_equal(mean - truth, archived)


def folder(r, model, seed):
    if model in ("111", "attention"):
        return r.original(model, seed)
    return r.DEST / f"{model}_{seed}"


def evaluate(r, model, seed):
    from real_models import make, make_arm

    t, obs = r.t, r.j.obs
    path = folder(r, model, seed)
    net = make(model, "base") if model in ("111", "attention") else make_arm(model)
    net.load_state_dict(
        t.load(path / "final.pt", map_location="cpu", weights_only=True)
    )
    net.to(obs.g.device).eval()
    selected = [
        i for i, name in enumerate(obs.layouts) if len(obs.sp["layouts"][name]) == 182
    ]
    assert len(selected) == 3 and len(obs.orig) == 180
    assert min(obs.orig) >= 429528 and max(obs.orig) + 6 < 438288
    with np.load(path / "errors.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["origins"], obs.orig)
        np.testing.assert_array_equal(z["layouts"], obs.layouts)
        errors = z["errors"][selected]
    assert errors.shape == (3, 180, 223, 7)
    valid = np.isfinite(errors)
    assert (valid.any(1).sum(1) == 211).all()
    assert (valid.sum((1, 2)) == CFG["valid_per_lead"]).all()
    scales = np.empty_like(errors, dtype=np.float64)
    with t.no_grad():
        for k, layout in enumerate(selected):
            codes = obs.sp["layouts"][obs.layouts[layout]]
            assert np.isin(codes, obs.sp["fit"]).all()
            ids = obs.gpu(codes)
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
                mean, sigma = predict(net, args)
                truth = obs.gd[pos + obs.future].transpose(1, 3).squeeze(3)
                sl = slice(j * 6, (j + 1) * 6)
                check_batch(
                    mean.cpu().numpy(),
                    sigma.cpu().numpy(),
                    truth.cpu().numpy(),
                    errors[k, sl],
                )
                scales[k, sl] = sigma.cpu().numpy()
    return errors, scales


def sources(r):
    schedules = r.verify_replay()
    lockfile = r.DEST / "lock.json"
    lock = r.read(lockfile)
    assert r.N == lock["steps"] == CFG["steps"] and r.SEEDS == lock["seeds"] == SEEDS
    assert lock["sources"]["replay"] == r.sha(r.REPLAY)
    assert lock["sources"]["real_models.py"] == r.sha(HERE / "real_models.py")
    assert lock["sources"]["score_design.json"] == r.sha(HERE / "score_design.json")
    assert lock["sources"]["core"] == r.core_sha256
    assert MODELS == r.read(HERE / "score_design.json")["models"]
    runs = {}
    for model in MODELS:
        for seed in SEEDS:
            path = folder(r, model, seed)
            rec = r.validate_archive(path, r.N, r.sha(path.parent / "lock.json"))
            assert (rec["arm"], rec["seed"]) == (model, seed)
            if model not in ("111", "attention"):
                assert (
                    rec["schedule"] == schedules[seed] == lock["schedules"][str(seed)]
                )
                base = model.split("_")[0]
                assert rec["initial"] == lock["starts"][f"{base}_{seed}"]["augmented"]
            runs[path.name] = {k: rec[k] for k in ("weights", "dev", "lock")}
    assert len(runs) == 12
    return dict(
        design=r.sha(DESIGN),
        script=r.sha(Path(__file__)),
        runs=runs,
        replay=r.sha(r.REPLAY),
        core=r.core_sha256,
    )


def csv_bytes(rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf8")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    work = HERE.parents[2] / "artifacts/ground_field_v2/attention_field/real"
    if not all(
        (work / f"{m}_{s}/receipt.json").is_file()
        for m in MODELS
        if m not in ("111", "attention")
        for s in SEEDS
    ):
        raise SystemExit("Waiting for all eight terminal fits.")
    import real_replay as r

    inputs = sources(r)
    manifest = OUT / "audit.json"
    if manifest.exists():
        saved = r.read(manifest)
        assert saved["sources"] == inputs and saved["exact_replays"] == 12
        for name in ("marginals.csv", "reliability.csv"):
            assert r.sha(OUT / name) == saved["files"][name]
        print("Verified existing frozen marginal scores", flush=True)
        return
    rows, binned = [], []
    for model in MODELS:
        errors, scales = zip(*(evaluate(r, model, seed) for seed in SEEDS))
        table, bins = summarize(model, errors, scales)
        rows.extend(table)
        binned.extend(bins)
        print(model, "both seeds exactly replayed on 2019 development", flush=True)
    assert len(rows) == 144 and len(binned) == 84
    OUT.mkdir(exist_ok=True)
    files = {}
    for name, table in (("marginals.csv", rows), ("reliability.csv", binned)):
        path, buf = OUT / name, csv_bytes(table)
        if not path.exists():
            with path.open("xb") as f:
                f.write(buf)
        assert path.read_bytes() == buf
        files[name] = r.sha(path)
    r.write(
        manifest,
        dict(
            sources=inputs,
            exact_replays=12,
            files=files,
            scope="Frozen 2019 development Gaussian marginals. No refitting or selection.",
        ),
    )


if __name__ == "__main__":
    main()
