"""Use only generated data to exercise the full point and paired metrics."""

import importlib.util
import numpy as np
import pytest
from compare import aggregate, macro, windows
from resampling import (
    Sampler,
    draw_blocks,
    year_samples,
    entries,
    horizon,
    paired,
    station_stat,
)
from spec import Case, BANDS
from state import calendar
from verification import Panel, LEADS, statistics, collapse, verify, archive


class ExamplePanel(Panel):
    def __init__(self, year=2017, m=13):
        rng = np.random.default_rng(year)
        t = calendar(year)
        a = rng.normal(100, 10, (len(t) + 90, m))
        a[rng.random(a.shape) < 0.055] = np.nan
        a[:200, 0] = np.nan
        y = windows(a)
        self.predictors = {
            "season": np.full(y.shape, 100.0),
            "split": np.nan_to_num(0.3 * y + 70 + np.linspace(0, 15, 90), nan=90.0),
            "persistence": np.full(y.shape, 120.0),
        }
        info = dict(origins=t, names=np.array(["case" + str(j) for j in range(m)]))
        super().__init__(
            Case("replay", year),
            synthetic=(info, {"variants": list(self.predictors)}, a),
        )

    def pred(self, name):
        return self.predictors[name]


def test_station_window_averaging(tmp_path):
    p = ExamplePanel()
    p.out = tmp_path
    v = p.pred("split")
    result, curve = verify(p)
    expected = archive(p, "rmse")
    assert len(result) == len(p.methods) * len(BANDS) * 3 and len(curve) == 3 * 90
    d = result.query("mode=='standard' and model=='split'").set_index("endpoint")
    for j, (name, (a, b)) in enumerate(BANDS.items()):
        y, x = aggregate(p.yday, v, a, b)
        x[:, p.nobs < 180] = np.nan
        e = x - y
        e[:, np.isfinite(e).sum(0) < 30] = np.nan
        assert abs(macro(e) - d.at[name, "rmse"]) < 1e-9
        assert abs(np.nanmean(e) - d.at[name, "pooled_bias"]) < 1e-9
        assert abs(np.sqrt(np.nanmean(e**2)) - d.at[name, "pooled_rmse"]) < 1e-9
        assert np.isclose(d.at[name, "rmse"], np.nanmean(expected["split"][:, j]))
    assert not p.keep()[:, 0].any() and p.keep(mode="any")[:, 0].any()
    assert (p.keep(mode="complete") <= p.keep()).all()
    assert not np.isfinite(expected["split"][0]).any()


def test_macro_is_not_micro():
    keep = np.array([[1, 1], [1, 0], [1, 0]], bool)[..., None]
    err = np.array([[2, 10], [2, 0], [2, 0]], float)[..., None]
    b = collapse(statistics(err, np.zeros_like(err), keep))
    assert b["rmse"].item() == 6 and b["mse"].item() == 52
    assert b["pooled_rmse"].item() == np.sqrt(28)
    assert b["bias"].item() == 6 and b["pooled_bias"].item() == 4
    assert b["records"].item() == 4 and b["sites"].item() == 2


def test_blocks_against_explicit_resampling():
    rng = np.random.default_rng(7)
    p = ExamplePanel()
    w = draw_blocks(p.n, 90, 31, rng)
    good = p.keep()
    e = p.error("split")
    test = station_stat(e**2, good, w)
    rng = np.random.default_rng(7)
    for i in range(31):
        starts = rng.integers(p.n, size=4)
        idx = ((starts[:, None] + np.arange(90)) % p.n).ravel()[: p.n]
        np.testing.assert_array_equal(np.bincount(idx, minlength=p.n), w[i])
        np.testing.assert_allclose(macro(e[idx]), test[i], atol=1e-8)
    assert (draw_blocks(p.n, p.n, 8, rng) == 1).all()


def test_outer_balance_horizon_and_simultaneous():
    shape = (4, 2, 90)
    x = np.ones(shape) * 2
    x[:, 1, 2] = -0.5
    x[:, 0, 7:] = -0.1
    b = x[:, None] + np.random.default_rng(6).normal(0, 0.02, (4, 100, 2, 90))
    samples = year_samples(x, b, 13)
    assert samples["years"].shape == (256, 2, 90)
    np.testing.assert_allclose(samples["combined"].mean(0), b.mean((0, 1)))
    table = entries(
        "original",
        [("season", "split"), ("persistence", "split")],
        LEADS,
        x,
        samples["combined"],
        [2022, 2023, 2024, 2025],
        90,
        "combined",
        True,
    )
    assert np.isfinite(table.critical).all()
    rec = horizon(table)[0]
    assert rec["first_uninterrupted"] == 2 and rec["later_positive"] == [4, 5, 6, 7]


def test_paired_windows():
    panel = ExamplePanel(2016)
    a, b = paired(panel, [("season", "split")], [30, 90], 44, "cpu")
    truth = macro(panel.error("season")) - macro(panel.error("split"))
    np.testing.assert_allclose(a[0], truth, atol=1e-7)
    assert np.isfinite(b).all() and b.shape == (2, 44, 1, len(BANDS))


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="Need Torch")
def test_cuda():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("No CUDA")
    p = ExamplePanel(2018, 5)
    e = p.error("split", daily=True) ** 2
    w = draw_blocks(p.n, 120, 390, np.random.default_rng(12))
    v = p.keep(daily=True)
    cpu = Sampler(v, w).evaluate(e)
    gpu = Sampler(v, w, device="cuda").evaluate(e)
    np.testing.assert_allclose(cpu, gpu, rtol=3e-6, atol=1e-5)
