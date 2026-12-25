import numpy as np
from frames import REGIONS, MEMBERS, FIRST, timeline
from transfer_metrics import score, MAIN, OTHER, COMPARISONS, aggregate, tag, blocks_for
from adjust_fields import fit_combination


def test_out_of_sample():
    rng = np.random.default_rng(441)
    y = rng.normal(size=(164, 6, 7)) * 15
    z = rng.normal(size=y.shape) * 3
    x = rng.normal(size=(164, 6, 2))
    feat = np.abs(rng.normal(size=(*x.shape[:2], 3)))
    y += z * 0.5
    y[5:22, 3:] = np.nan
    p = np.full((9, 2, 7), 2.0)
    k = np.full((9, 2, 2), -2.0)
    outputs, summary, coeffs = fit_combination(
        (y, feat, x), (np.arange(9), feat[:9, :2], k), z, p
    )
    assert len(summary) == 7 * 4 and len(coeffs) == 7 * 22
    assert np.all(outputs["half"] == 0) and np.all(outputs["half_wide"] == 0)
    assert np.max(abs(outputs["context"])) <= 2
    np.testing.assert_allclose(
        summary[summary.layer == "context"].neural_mean,
        (outputs["context"].mean((0, 1)) + 2) / 4,
    )


def test_common_resamples():
    rng = np.random.default_rng(431)
    g = rng.uniform(-1, 1, size=(6, 8)).astype("f4")
    ts = timeline("2022-25")
    x = blocks_for("east", ts, g, 97)
    y = blocks_for("japan", ts[16:], g, 97)
    np.testing.assert_array_equal(x.B, y.B)
    np.testing.assert_array_equal(x.t[16:], y.t)
    assert (x.station != y.station).any()


def test_paired_scores():
    all_needed = set(sum(MAIN + OTHER + COMPARISONS, ()))
    rng = np.random.default_rng(44)
    ts = timeline("2022-25")[::6]
    g = rng.uniform(-1, 1, size=(9, 8)).astype("f4")
    obs = rng.normal(size=(len(ts), len(g), 7))
    obs[:190, 0] = np.nan
    obs[:65, 1] = np.nan
    data = {
        key: {m: rng.normal(size=obs.shape) * 0.4 for m in MEMBERS}
        for key in sorted(all_needed)
    }

    def synthetic(r, h):
        yield from ((k, v) for k, v in data.items() if k == tag(k, r))

    estimates = {}
    for region in ("east", "west"):
        results, annual, seeds, coverage, bounds = score(
            region, ts, g, obs, synthetic, draws=73
        )
        for key in results:
            simple = np.mean(
                [
                    np.sqrt(np.nanmean((a[:, 1:] - obs[:, 1:]) ** 2, 0)).mean(0)
                    for a in data[key].values()
                ],
                0,
            )
            np.testing.assert_allclose(simple, results[key][0, 0, :7], atol=1.0e-12)
        if region == "west":
            assert bounds.gate_sim_hi.notna().sum() == 8
        else:
            estimates[region] = results
    intervals, spread = aggregate({r: estimates["east"] for r in REGIONS})
    assert intervals.transfer_sim_hi.notna().sum() == 5
    assert intervals.gate_sim_hi.notna().sum() == 8
    np.testing.assert_allclose(spread.leave_min, spread.leave_max)
