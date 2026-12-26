"""Secondary reconstruction at launch sites with the archived GNSS reference mask."""

import numpy as np
import pandas as pd

from cutoff_ties import restore, apply_ties
from sounding_scores import inputs, release_mjd, station_metrics
from sounding_surface import BASE, FIELD
from gpt3_baseline import DEFAULT_GRID, predict
from domain import H, table, dump, digest
from geostatistics import spatial_inputs, kriging
from products import properties
from vertical_issue import recent
from profile_support import combine, site_matrix
from vertical_score import ByStation
from resampling import DRAWS, multiplicities, stats


def estimates(data, sample, refs):
    """No surface or profile values are used to compute these estimates."""
    g = sample["g"].astype(float)
    q = sample["q"][:len(sample["sites"])].astype(float)
    c, d, _, lift = spatial_inputs(g, q)
    hour = data.hour.to_numpy()
    site = pd.Index(sample["sites"]).get_indexer(data.station)
    np.testing.assert_array_equal(data.release.to_numpy().astype("datetime64[h]").astype(int), hour)
    assert min(site) >= 0 and np.isin(hour, sample["ts"]).all()
    np.testing.assert_allclose(refs.height.to_numpy(), 3000*g[:, 2], atol=0.001, rtol=0)
    np.testing.assert_allclose(data.height.to_numpy(), 3000*q[site, 2], atol=0.001, rtol=0)
    times, back = np.unique(hour, return_inverse=True)
    z = sample["z"][times - int(sample["start"])].astype(float)
    patterns, inverse = np.unique(np.isfinite(z), axis=0, return_inverse=True)
    key = inverse.ravel()[back.ravel()]
    ids = np.empty((len(hour), 24), int)
    w = np.empty(ids.shape, float)
    ties = restore('sounding', d, patterns)
    for i, mask in enumerate(patterns):
        index, weight = kriging(c, d, mask, k=24)
        apply_ties(index, i, ties, c)
        rows = key == i
        ids[rows] = index[site[rows]]
        w[rows] = weight[site[rows]]
    w *= lift[site[:, None], ids]
    reports = z[back.ravel()[:, None], ids]
    # Pair the two climatologies at exactly the same launch minute, including
    # where the hourly GNSS report summarises other minutes in that hour.
    mjd = release_mjd(data.release)
    r = predict(DEFAULT_GRID, *(refs[k].to_numpy()[ids] for k in ("lat", "lon", "height")),
                mjd[:, None])
    b = predict(DEFAULT_GRID, data.lat, data.lon, data.height, mjd)
    output = {"kriging": (reports*w).sum(1)}
    for name, field in (("gpt3_an_ok", "gpt3_mm"), ("gpt3_saas_ok", "saas_mm")):
        output[name] = b[field] + ((reports-r[field])*w).sum(1)
    if not all(np.isfinite(v).all() for v in output.values()):
        raise ValueError("Invalid corrected delay")
    return output


def run():
    data, errors = inputs()
    _, sample = next(recent())  # verifies the archived series and retained 179 reference indices
    refs = properties("references").iloc[sample["ids"]]
    assert len(refs) == 179 and len(data) == 39438 and data.station.nunique() == 19
    pred = estimates(data[["station", "hour", "release", "height", "lat", "lon"]], sample, refs)
    truth = data.integral.to_numpy()
    diff = pred.pop("kriging") - truth - errors["kriging"][0]
    np.testing.assert_allclose(diff, 0, rtol=0, atol=1.e-8)
    errors.update({k: v[None] - truth for k, v in pred.items()})
    engine = ByStation(data.hour.to_numpy(), data.station.to_numpy(), 2022)
    matrix = {k: site_matrix(engine, v) for k,v in errors.items()}
    output = []
    for minimum in (1, 120):
        mask = engine.count.sum(axis=0) >= minimum
        count = int(mask.sum())
        weights = multiplicities(count, DRAWS, np.random.default_rng(20261226 + count))
        s = {k: combine(v[:, mask], weights) for k,v in matrix.items()}
        for k in pred:
            actual = station_metrics(data.station.to_numpy(), errors[k]).loc[engine.names[mask]]
            np.testing.assert_allclose(s[k][0], actual.macro_rmse_mm.mean(), atol=1e-9, rtol=0)
        names = {f"{a}-{b}": s[a]-s[b] for a in ("111","kriging") for b in pred}
        comparisons = {**s, **names,
                       "gpt3_an_ok-gpt3": s["gpt3_an_ok"]-s["gpt3"],
                       "gpt3_saas_ok-saas_gpt3": s["gpt3_saas_ok"]-s["saas_gpt3"],
                       "gpt3_saas_ok-gpt3_an_ok": s["gpt3_saas_ok"]-s["gpt3_an_ok"]}
        out = stats(comparisons, simultaneous=list(names)).assign(
            minimum=minimum, sites=count, launches=int(engine.count[:, mask].sum()))
        previous = pd.read_csv(BASE / "sounding_intervals.csv", dtype={"name":str})
        check = out.merge(previous[previous["sample"].eq("all") & previous.minimum.eq(minimum)],
                          on="name", suffixes=("", "_old"), validate="1:1")
        assert len(check) == 6
        for col in ("estimate","lo","hi"):
            np.testing.assert_allclose(check[col], check[col+"_old"], atol=1e-8, rtol=0)
        output.append(out)
    result = pd.concat(output, ignore_index=True)
    table(BASE / "sounding_residual.csv", result)
    checks = BASE / "sounding_residual_checks.json"
    info = dict(
        post_hoc=True, references=len(refs), archive_sha256=digest(H / "hourly_archive.json"),
        reference_access_code_sha256=digest(FIELD / "vertical_issue.py"),
        releases=len(data), distinct_hours=data.hour.nunique(), background_phase="release minute",
        max_kriging_discrepancy_mm=float(abs(diff).max()), draws=DRAWS)
    # BLAS builds differ in the last bits. Retain the original audit record.
    if checks.exists():
        import json
        archived = json.loads(checks.read_bytes())
        assert archived["max_kriging_discrepancy_mm"] < 1e-8
        info["max_kriging_discrepancy_mm"] = archived["max_kriging_discrepancy_mm"]
    dump(checks, info)
    print(result[["name","estimate","lo","hi","sim_lo","sim_hi","sites"]].round(4).to_string(index=False))


if __name__ == "__main__":
    run()
