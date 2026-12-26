"""Secondary analysis of already released 0 h scores. No new forecast issue or fitting."""
import sys
from cutoff_ties import restore, apply_ties
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / "20261225_field_learning"
sys.path.insert(0, str(ORIGINAL))

from catalog import means
from domain import digest, frame, inputs
from geostatistics import spatial_inputs, kriging
from gpt3_baseline import DEFAULT_GRID, GRID_SHA256, predict
from release import released, OBS
from resampling import Blocks, Macro, stats


def columns(sites, ts, offset=0.5):
    """Use a nominal bin midpoint. No information on actual sample minutes."""
    met = predict(DEFAULT_GRID, sites.lat.to_numpy(), sites.lon.to_numpy(),
                  sites.height.to_numpy(), 40587.0 + (ts[:, None] + offset) / 24)
    return np.stack((met["gpt3_mm"], met["saas_mm"]), -1)


def correction(g, q, z, background_r, background_q, *, replay=False):
    """Reuse exactly the original ordinary-kriging weights on lifted residuals."""
    cov, dx, _, lift = spatial_inputs(g.astype(float), q.astype(float))
    masks, ix = np.unique(np.isfinite(z), axis=0, return_inverse=True)
    out = np.empty_like(background_q)
    reference = np.empty(out.shape[:2], dtype=float)
    error = z[:, :, None] - background_r
    ties = restore('gnss', dx, masks) if replay else {}
    for i, mask in enumerate(masks):
        t = np.flatnonzero(ix.ravel() == i)
        ids, weights = kriging(cov, dx, mask, k=24)
        apply_ties(ids, i, ties, cov)
        wh = weights * np.take_along_axis(lift, ids, axis=1)
        reference[t] = (wh * z[t][:, ids]).sum(-1)
        out[t] = background_q[t] + (wh[..., None] * error[t][:, ids]).sum(-2)
    if not np.isfinite(out).all():
        raise ValueError("Missing estimate")
    return out, reference


def describe(y, predictions, use):
    """Each fit is evaluated before taking the arithmetic mean across fits."""
    n = use.sum(axis=0)
    ix = n > 0
    if not ix.any():
        raise ValueError("Empty stratum")
    scores = []
    for pred in predictions:
        err = np.where(use, pred - y, 0.0)
        loss = np.square(err).sum(0)[ix] / n[ix]
        scores.append([np.sqrt(loss).mean(), (abs(err).sum(0)[ix] / n[ix]).mean(),
                       (err.sum(0)[ix] / n[ix]).mean(), np.sqrt(np.square(err).sum() / n.sum())])
    return dict(zip(["rmse", "mae", "bias", "pooled_rmse"], np.mean(scores, axis=0)))


def assess():
    # Compute all empirical values using only clock, static geometry and reporting inputs.
    x = inputs()
    refs, sites = frame()
    ts = x["ts"]
    for rows, label, positions in [(sites, "names", "q"), (refs, "refs", "g")]:
        np.testing.assert_array_equal(rows.station.to_numpy(), x[label])
        np.testing.assert_allclose(rows.height, x[positions][:, 2] * 3000, rtol=0, atol=0.001)
    start = int(x['start'])
    z = x["z"][ts - start].astype(float)
    bg_q = columns(sites, ts)
    bg_r = columns(refs, ts)
    alt_q = columns(sites, ts, offset=0)
    augmented, reference = correction(x["g"], x["q"], z, bg_r, bg_q, replay=True)
    vals = {"gpt3_an": [bg_q[:, :, 0]], "gpt3_saas": [bg_q[:, :, 1]],
            "gpt3_an_ok": [augmented[:, :, 0]], "gpt3_saas_ok": [augmented[:, :, 1]]}
    # Already released and hash-verified observations. Never call the archive extractor.
    sample, truth, lat = released()
    np.testing.assert_array_equal(ts, sample["ts"])
    np.testing.assert_array_equal(lat, sites.lat)
    for name in ["111", "kriging", "attention", "trees", "idw"]:
        vals[name] = [v[:, :, 0].astype(float) for _, v in means(name, lat)]
    np.testing.assert_allclose(reference, vals["kriging"][0], atol=1e-9, rtol=0)
    y = truth[:, :, 0]
    valid = np.isfinite(y)
    variables = Blocks(ts, sample["q"])
    # Only the first of seven original endpoints enters this reconstruction audit.
    macro = Macro(variables, np.isfinite(truth), 120)
    use = valid & macro.eligible[:, 0][None, :]
    if (len(ts), use.any(0).sum(), use.sum()) != (2676, 148, 264853):
        raise ValueError("Unexpected evaluation set")
    def measure(p):
        # A single endpoint via the same paired block multiplicities as Macro.evaluate.
        from resampling import ratio, time_sum
        e = np.where(valid, p - y, 0.0)
        ss = variables.B @ time_sum(e * e, variables.t)
        keep = macro.keep[:, :, 0]
        rmse = np.sqrt(ratio(ss, macro.count[:, :, 0]))
        w = variables.station * keep
        return ratio((w * np.where(keep, rmse, 0.)).sum(axis=1), w.sum(axis=1))
    scores = {name: np.mean([measure(p) for p in ps], axis=0) for name, ps in vals.items()}
    point = pd.read_csv(ORIGINAL / "evidence/means.csv", dtype={"model": str})
    known = point.query("region=='all'").set_index("model").now
    for key in ("111", "kriging", "attention", "trees", "idw"):
        np.testing.assert_allclose(scores[key][0], known[key], atol=1e-8, rtol=0)
    # Verify independently against the original seven-lead bootstrap pipeline.
    original = np.mean([macro.evaluate(p.astype(float) - truth)[:, 0, 0, 0]
                        for _, p in means("111", lat)], axis=0)
    np.testing.assert_allclose(original, scores["111"], rtol=0, atol=5e-11)
    old = pd.read_csv(ORIGINAL / "evidence/mean_ci.csv")
    row = old.query("region=='all' and endpoint=='now' and sampling=='two_way' and name=='111-kriging'").iloc[0]
    delta = scores["111"] - scores["kriging"]
    np.testing.assert_allclose(np.quantile(delta[1:], [.025, .975]), [row.lo, row.hi], atol=1e-8)
    specs = {"raw": [("111","gpt3_an"), ("111","gpt3_saas"), ("gpt3_saas","gpt3_an")],
             "residual": [(a, b) for a in ["111", "kriging"] for b in ["gpt3_an_ok", "gpt3_saas_ok"]]}
    intervals = [stats(scores).assign(family="individual")]
    steps = {"gpt3_an_ok-gpt3_an": scores["gpt3_an_ok"] - scores["gpt3_an"],
             "gpt3_saas_ok-gpt3_saas": scores["gpt3_saas_ok"] - scores["gpt3_saas"],
             "gpt3_saas_ok-gpt3_an_ok": scores["gpt3_saas_ok"] - scores["gpt3_an_ok"]}
    intervals.append(stats(steps).assign(family="descriptive"))
    for family, pairs in specs.items():
        changes = {a+"-"+b: scores[a] - scores[b] for a, b in pairs}
        intervals.append(stats(changes, simultaneous=list(changes)).assign(family=family))
    height = sites.height.to_numpy()
    levels = {"all": np.ones(len(height), bool), "below500": height < 500,
              "500to1500": (height >= 500) & (height < 1500), "from1500": height >= 1500}
    rows = []
    for level, eligible in levels.items():
        mask = use & eligible[None, :]
        for name, ps in vals.items():
            metrics = describe(y, ps, mask)
            if level == "all":
                np.testing.assert_allclose(metrics["rmse"], scores[name][0], atol=1e-10)
            rows.append(dict(altitude=level, model=name, stations=int(mask.any(0).sum()),
                             records=int(mask.sum()), **metrics))
    checks = dict(status="post hoc, reconstruction at issue only", phase="UTC hour + 30 min",
                  sources={fn.name: digest(fn) for fn in [
                       ORIGINAL / "evaluation_seal.json", ORIGINAL / "queries.csv",
                       ORIGINAL / "evidence/means.csv", ORIGINAL / "evidence/mean_ci.csv",
                       ORIGINAL / "reference_snapshot.json", OBS, DEFAULT_GRID]},
                  time_blocks=len(variables.time), spatial_blocks=len(variables.space),
                  seed=variables.seed, draws=variables.draws,
                  max_kriging_discrepancy_mm=float(np.abs(reference-vals["kriging"][0]).max()),
                  start_instead_of_midpoint_change_mm={
                      tag: describe(y, [alt_q[:, :, j]], use)["rmse"] - scores[tag][0]
                      for j, tag in enumerate(("gpt3_an", "gpt3_saas"))})
    if checks["sources"][DEFAULT_GRID.name] != GRID_SHA256:
        raise ValueError("Unexpected coefficients")
    return pd.DataFrame(rows), pd.concat(intervals, ignore_index=True), checks


if __name__ == "__main__":
    results, intervals, info = assess()
    print(results.head(9).round(5).to_string(index=False))
    print(intervals[["name", "estimate", "sim_lo", "sim_hi"]].round(5).to_string(index=False))
    for name, data in [("metrics", results), ("intervals", intervals)]:
        data.to_csv(HERE / f"gnss_{name}.csv", index=False, float_format="%.12g", lineterminator="\n")
    (HERE / "gnss_checks.json").write_text(json.dumps(info, indent=2) + "\n",
                                          encoding="utf-8", newline="\n")
