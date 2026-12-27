"""Public numerical checks, including synthetic resampling and scale controls."""

from paired import HERE, SOURCE, PLAN, digest, read, Blocks, rmse_draws
from scales import calendar, moments, score_folds
from uncertainty import contrasts
import numpy as np
import pandas as pd


def near(x, y):
    np.testing.assert_allclose(x, y, rtol=1e-8, atol=2e-9)


def synthetic():
    rng = np.random.default_rng(27122026)
    ts = (
        np.arange("2019-01-01", "2020-01-01", 2, dtype="datetime64[D]")
        .astype("datetime64[h]")
        .astype(int)
    )
    q = rng.normal(size=(9, 3))
    error = rng.normal(size=(len(ts), len(q), 7))
    valid = rng.random(error.shape[:2]) > 0.25
    b = Blocks(ts, q, draws=5)
    tw = b.B[:, b.t]
    counts = tw @ valid
    w = b.station / b.station.sum(1, keepdims=True) / np.sqrt(counts)
    got = rmse_draws(error, valid, b, w)
    for i in range(len(tw)):
        avg = np.average((error**2) * valid[..., None], axis=0, weights=tw[i])
        prob = np.average(valid, axis=0, weights=tw[i])
        near(
            got[i],
            np.average(np.sqrt(avg / prob[:, None]), axis=0, weights=b.station[i]),
        )
    group, train, fw = calendar(ts, 6)
    assert np.array_equal(np.flatnonzero(fw), np.arange(5))
    for k in range(12):
        assert (
            np.abs(ts[group == k, None] - ts[train[k, group].astype(bool)]).min() > 342
        )
    y = rng.normal(size=(len(ts), 4))
    y[::4, 1] = np.nan
    y[:12, 3] = np.nan
    m = np.stack([y, 3 * y])[:, None]
    months = np.stack(
        [
            moments(
                y[group == k], m[:, :, group == k], np.array([0, 2]), np.array([1, 3])
            )
            for k in range(12)
        ]
    )
    # The second pair has fewer than six shared observations in January.
    assert not months[0, :, 1].any()
    x = months[:, 1, 0]
    n, yy, mm, ym, aa = x.T
    near(mm, 5 * yy)
    near(ym, 2 * yy)
    near(aa, 4 * yy)
    cv, shifts = score_folds(x[None], train, np.eye(12))
    weighted = x[None] * rng.multinomial(12, np.full(12, 1 / 12), size=50)[:, :, None]
    direct = score_folds(weighted, train, np.eye(12))[1]
    grouped = contrasts(weighted, train)
    for key in direct:
        near(direct[key], grouped[key])
    for key, beta in [("slope", 2 / 5), ("restore", 1 / np.sqrt(5))]:
        diff = []
        for k in range(12):
            xx = y[group == k, 0] - y[group == k, 1]
            xx = xx[np.isfinite(xx)]
            xx -= xx.mean()
            diff.extend([xx * (1 - beta), xx * (1 - 3 * beta)])
        near(cv - shifts[key], np.sqrt(np.mean(np.concatenate(diff) ** 2)))


def tables():
    meta = read(HERE / "inputs.json")
    assert meta["plan"] == digest(HERE / "plan.json")
    for script, sha in meta["imports"].items():
        assert sha == digest(SOURCE / script)
    assert len(meta["sha256"]) == 16
    means = (
        pd.read_csv(HERE / "matched.csv", dtype={"model": str})
        .set_index(["model", "refs", "h"])
        .rmse
    )
    assert means.index.is_unique and len(means) == 168
    terms = pd.read_csv(HERE / "interactions.csv").set_index("name")
    cost = pd.read_csv(HERE / "deletions_pct.csv").set_index("name")
    assert len(terms) == 36 and len(cost) == 84
    for frame in (terms, cost):
        assert frame.index.is_unique and (frame.valid_draws == 4096).all()
        near(frame.sim_lo, frame.estimate - frame.critical * frame.se)
        near(frame.sim_hi, frame.estimate + frame.critical * frame.se)
    for name, value in cost.estimate.items():
        model, refs, label = name.split("/")
        idx = int(refs), int(label[1:])
        near(value, 100 * (means[(model, *idx)] / means[("111", *idx)] - 1))
    for name, value in terms.estimate.items():
        key, refs, label = name.split("/")
        total = 0.0
        for r, n in enumerate(map(int, refs.split("-"))):
            for t, h in enumerate(map(int, label.replace("h", "").split("-"))):
                m = means.xs((n, h), level=("refs", "h"))
                interaction = (
                    sum(
                        m["11" + z] - m["01" + z] - m["10" + z] + m["00" + z]
                        for z in "01"
                    )
                    / 2
                )
                contrast = {
                    "G": m["111"] - m["011"],
                    "Q": m["111"] - m["101"],
                    "GxQ": interaction,
                }[key]
                total += (-1) ** (r + t) * contrast
        near(total, value)
    gates = pd.read_csv(HERE / "gate.csv", dtype={"model": str})
    for row in gates.itertuples():
        upper = cost.loc[cost.index.str.startswith(row.model + "/"), "sim_hi"].max()
        near(row.max_upper_pct, upper)
        assert row.recommend == (
            upper < PLAN["factorial"]["margin_pct"] and row.tracked_flop_change < 0
        )
    inc = pd.read_csv(HERE / "increments.csv")
    near(inc.mean_gamma / inc.obs_gamma, inc.semivariance_ratio)
    near(1 / (inc.restore**2), inc.semivariance_ratio)
    near(inc.pred_resid_product, 2 * inc.mean_gamma * (inc.slope - 1))
    near(inc.rmse**2, 2 * (inc.obs_gamma - inc.mean_gamma - inc.pred_resid_product))
    near(
        inc.rmse**2 - (inc.rmse - inc.oracle_scalar_gain) ** 2,
        2 * inc.mean_gamma * (1 - inc.slope) ** 2,
    )
    for _, sub in inc.groupby(["h", "lo", "hi", "scale"]):
        a = sub.set_index("height")
        parts = a.loc[["low", "high"]]
        near(parts.records.sum(), a.loc["all", "records"])
        near(
            np.average(parts.rmse**2, weights=parts.records), a.loc["all", "rmse"] ** 2
        )
    tests = pd.read_csv(HERE / "transport.csv")
    assert len(tests) == 2 * len(inc) == 144
    near(np.repeat(inc.rmse.to_numpy(), 2), tests.cv_base)
    robust = tests.filter(regex="(_gain|_min_)").min(axis=1) > 0
    assert (tests.passes == (tests.supported & robust)).all()
    sensitivity = pd.read_csv(HERE / "sensitivity.csv")
    assert len(sensitivity) == 16 and (sensitivity.joint_draws == 4096).all()
    near(
        sensitivity.sim_hi - sensitivity.estimate, sensitivity.se * sensitivity.critical
    )
    near(
        sensitivity.estimate - sensitivity.sim_lo, sensitivity.se * sensitivity.critical
    )
    index = tests[tests.height == "all"].set_index(["h", "lo", "hi", "scale", "rule"])
    for row in sensitivity.itertuples():
        lead, bounds, centre, rule = row.name.split("/")
        lo, hi = map(int, bounds.split("-"))
        near(row.estimate, index.loc[(int(lead[1:]), lo, hi, centre, rule)].cv_gain)


if __name__ == "__main__":
    synthetic()
    tables()
    print(
        "Verified paired effects, scale controls, independent synthetic calculations and public decisions."
    )
