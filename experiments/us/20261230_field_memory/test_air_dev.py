"""No local input data needed for the air-field four-cell checks."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("air_dev", HERE / "air_dev.py")
dev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dev)


def test_out_of_scope_rejected_before_file_access():
    for y in [2019, 2020]:
        with pytest.raises(ValueError):
            dev.read_sites("temperature", y, None, "train")
    with pytest.raises(ValueError):
        dev.read_sites("temperature", 2018, None, "reserve")
    with pytest.raises(ValueError):
        dev.fit_clock([(2018, np.zeros((8759, 1)))])
    with pytest.raises(ValueError):
        dev.read_sites("ozone", 2018, pd.DataFrame({"role": ["reserve"]}), "dev")


def test_clock_does_not_fill_from_future_or_other_sites():
    a = np.full((len(dev.dates(2016)), 2), np.nan)
    a[0] = [0, 10]
    a[24] = [2, 8]
    a[-1] = [4, 6]
    fitted = dev.fit_clock([(2016, a)])
    np.testing.assert_allclose(fitted[1], [1, 9])
    np.testing.assert_allclose(fitted[25], [1, 9])
    np.testing.assert_allclose(fitted[26], [2, 8])


def test_raw_reconstruction_matches_four_cells():
    rng = np.random.default_rng(17)
    v = rng.normal(size=(390, 16))
    base = rng.normal(size=v.shape)
    v[rng.random(v.shape) < 0.4] = np.nan
    v[:, 11] = np.nan
    v[:2, 11] = 1000.0
    v[349:352, :3] = 0.0
    w = np.arange(1.0, 17.0)
    w /= w.sum()
    t = 350
    f, _ = dev.forecasts(v, base, w, np.array([t]))
    manual = []
    for a, b in ((None, False), (0, False), (0, True), (1, False), (1, True)):
        keys = np.zeros_like(v, dtype=bool)
        keys[t - 336 : t - 1] = True
        if a is not None:
            keys[t - 1, a] = True
        if b:
            keys[t, 2] = True
        avg = 0.0
        for j in range(16):
            idx = np.flatnonzero(keys[:, j] & np.isfinite(v[:, j]))
            contribution = base[t, j]
            if len(idx):
                last = idx[-1]
                contribution += (v[last, j] - base[last, j]) * np.exp((last - t) / 6)
            avg += w[j] * contribution
        manual.append(avg)
    np.testing.assert_allclose(f[0], manual)
    v[t + 1 :] = 5000.0
    v[t - 1, 2:] = 600.0
    v[t, :2] = 200.0
    v[t, 3:] = 700.0
    f2, _ = dev.forecasts(v, base, w, np.array([t]))
    np.testing.assert_array_equal(f, f2)
    v[t, 2] += 2
    f3, _ = dev.forecasts(v, base, w, np.array([t]))
    np.testing.assert_allclose((f3 - f)[0], [0.0, 0.0, 2 * w[2], 0.0, 2 * w[2]])


def test_additive_cross_term_invariant_to_target():
    f = np.array([10.0, 11.0, 13.0, 9.0, 11.0])
    for target in (-30.0, 0.0, 11.0, 30.0):
        assert dev.get_contrasts((f - target) ** 2)["D"] == -8


def test_crossed_bootstrap_matches_direct_pairs():
    df = pd.read_csv(HERE / "air/dev_blocks.csv", dtype={"site": str})
    df = df[df.domain == "temperature"]
    reps = 100
    days = 14
    slots = np.unique((dev.ISSUES + 1) // (24 * days))
    config = json.loads(dev.DESIGN.read_bytes())
    seed = config["bootstrap_seed"]
    times = np.random.default_rng(seed + days).multinomial(
        len(slots), np.ones(len(slots)) / len(slots), size=reps
    )
    areas = sorted(set(df.space))
    draws = np.random.default_rng(seed + days + 1000).multinomial(
        len(areas), np.ones(len(areas)) / len(areas), size=reps
    )
    manual = []
    for i in range(reps):
        per_site = []
        for _, rows in df.groupby("site"):
            mult = draws[i, areas.index(rows.space.iloc[0])]
            t = times[i, np.searchsorted(slots, rows.week // 2)]
            per_site.extend([np.dot(rows.cross, t) / np.dot(rows.n, t)] * mult)
        manual.append(np.mean(per_site))
    stats = dev.intervals(df, days, reps, seed, "temperature")
    np.testing.assert_allclose(
        np.quantile(manual, [0.025, 0.975]), stats["percentiles"]["D"], atol=1e-11
    )


def test_weekly_totals_match_split_and_public_contrasts():
    df = pd.read_csv(HERE / "air/dev_blocks.csv", dtype={"site": str})
    expected = pd.read_csv(HERE / "air/splits_blocks.csv")
    expected = expected[
        (expected.year == 2018) & (expected.days == 7) & (expected.fixed > 0)
    ]
    counts = expected.set_index(["domain", "space", "time_id"]).fixed.sort_index()
    actual = df.groupby(["domain", "space", "week"]).n.sum().sort_index()
    assert list(actual.index) == list(counts.index)
    np.testing.assert_array_equal(actual.to_numpy(), counts.to_numpy())
    scores = json.loads((HERE / "air/dev_summary.json").read_bytes())
    for domain, r in df.groupby("domain"):
        x = r.groupby("site")[["cross", "n"]].sum()
        np.testing.assert_allclose(
            (x.cross / x.n).mean(), scores[domain]["contrasts"]["D"], atol=1e-11
        )
