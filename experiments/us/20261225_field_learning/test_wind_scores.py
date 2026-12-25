from itertools import permutations

import numpy as np
import pandas as pd

from wind_scores import (
    Resample,
    group_ids,
    centred,
    changes,
    dot,
    agreement,
    accuracy,
    structure,
    SCENARIOS,
    FAMILY,
)


def frame():
    rng = np.random.default_rng(8181)
    d = pd.DataFrame(
        {
            "station": np.repeat(["north", "south", "west"], 99),
            "nominal": np.tile(pd.date_range("2022-01-01", periods=99, freq="12h"), 3),
            "share": np.ones(297),
            "integral": rng.uniform(25, 170, 297),
        }
    )
    d["hour"] = d.nominal.to_numpy(dtype="datetime64[h]").astype("i8") - rng.choice(
        [0, 1], len(d)
    )
    d.loc[d.hour < 455832, "hour"] = 455832
    return d, rng


def test_permutation_expectation():
    a = np.array([[2.0, -3.0], [3.0, 4.0], [4.0, -1.0], [1.0, 1.0], [0.0, 1.0]])
    w = np.array([[0.1, 0.2], [3.0, -5.0], [4.0, -1.0], [10.0, 0.0], [0.0, 1.0]])
    c = np.array([0, 0, 0, 1, 1])
    r = np.mean(
        [
            dot(a, w[list(i + j)]).sum()
            for i in permutations(range(3))
            for j in permutations([3, 4])
        ]
    )
    np.testing.assert_allclose(
        dot(a, w).sum() - r, dot(centred(a, c), centred(w, c)).sum(), atol=1e-12
    )
    np.testing.assert_allclose(
        centred(a + np.array([9.0, 42.0]), c), centred(a, c), atol=1e-13
    )


def test_exact_day_allowed_but_not_missing():
    d, rng = frame()
    ok = rng.random(len(d)) > 0.15
    d.loc[55, "nominal"] = pd.Timestamp("2022-01-28 18:00")
    ix, g = group_ids(d, ok)
    assert np.all(ok[ix]) and 55 not in ix and np.bincount(g).min() >= 8
    a, b = changes(d, ix)
    assert np.all(d.station.to_numpy()[ix[a]] == d.station.to_numpy()[ix[b]])
    np.testing.assert_array_equal(
        d.nominal.to_numpy()[ix[b]] - d.nominal.to_numpy()[ix[a]],
        np.timedelta64(24, "h"),
    )
    assert len(a) < len(ix) - 6


def test_weighted_rmse_and_alignment_from_raw_records():
    d, rng = frame()
    valid = np.flatnonzero(rng.random(len(d)) > 0.1)
    u = rng.normal(size=(len(valid), 2)) * 8.0
    v = rng.normal(size=u.shape) * 12.0
    boot = Resample(d, 2022, draws=47)
    fit, _ = agreement(u, v, valid, boot)
    error = u[:, 0] + 2 * v[:, 1] + 4.0
    macro, pooled, per = boot.rmse(valid, error)
    assert np.isclose(macro[0, 0], per.mean())
    tc, ss = np.unravel_index(boot.label[valid], boot.shape)
    for method in (0, 1):
        for r in range(48):
            m = boot.B[r, tc] * boot.A[method, r, ss]
            if m.sum() == 0:
                continue
            repeat = m.astype(int)
            x, y = (np.repeat(z, repeat, axis=0) for z in (u, v))
            field = np.linalg.norm(x) * np.linalg.norm(y)
            np.testing.assert_allclose(
                fit["D"][method, r], np.sum(x * y) / field, atol=1e-13
            )
            np.testing.assert_allclose(
                fit["vector_rmse"][method, r], np.sqrt(((x - y) ** 2).sum(1).mean())
            )
            np.testing.assert_allclose(
                pooled[method, r], np.sqrt(np.average(error**2, weights=m))
            )
            indiv = []
            for site in np.repeat(
                np.arange(len(boot.names)), boot.A[method, r].astype(int)
            ):
                use = ss == site
                if m[use].sum():
                    indiv.append(np.sqrt(np.average(error[use] ** 2, weights=m[use])))
            np.testing.assert_allclose(macro[method, r], np.mean(indiv))


def test_orientation_and_aligned_subset():
    d, rng = frame()
    d.loc[:7, "share"] = 0.8
    n = len(d)
    w = rng.normal(size=(n, 2)) * 45
    base = d.integral.to_numpy()
    pred = {s: base + v for s, v in zip(SCENARIOS, (1.0, 2.0, 4.0))}
    forecast = {"v0": w, "v6": -w, **pred}
    low = rng.normal(size=w.shape)
    low[:60] = np.nan
    wind = {"column": w, "surface": low}
    boot = Resample(d, 2022, draws=33)
    s, site, parts, diff = structure(d, forecast, wind, boot)
    assert diff < 1e-9
    for tag, v in (("v0", 1.0), ("v6", -1.0)):
        for transform in ("raw", "change", "centred"):
            np.testing.assert_allclose(s[f"{tag}_column_{transform}_D"], v)
    assert parts[1]["profiles"] == parts[2]["profiles"] < parts[0]["profiles"]
    scores, _, strata = accuracy(d, forecast, wind, boot)
    assert len(strata) == 1 and strata[0]["alignment"] == "other"
    assert strata[0]["change_reverse"] == -15
    assert set(FAMILY) <= set(s) | set(scores)
    np.testing.assert_allclose(scores[FAMILY[-1]], -3.0)
