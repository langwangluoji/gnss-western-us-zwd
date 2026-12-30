import numpy as np
import pytest

from diagnostics import read, check_table
from missing import kernel, moments, draw, readers, P, Z, train, summarize
from theory_check import pair_cov


def test_marginal_and_both_report_strata():
    cs = kernel(19, 35, -3)
    for i, a in enumerate((19, -19)):
        np.testing.assert_allclose(cs[:, [i, 2, 3]][:, :, [i, 2, 3]],
                                   pair_cov((35-a, 0), (-3-a, 0)))
    for law in (cs, np.stack([cs.mean(0)]*2)):
        for mode in ("tail", "random"):
            yes, no = [moments(law, mode, present) for present in (True, False)]
            np.testing.assert_allclose(P*yes+(1-P)*no, law.mean(0))
            if mode == "random":
                np.testing.assert_array_equal(yes, no)
            else:
                assert yes[2, 2] > no[2, 2]


def test_tail_strata_and_independent_gaussian_innovations():
    k = kernel(17, 37, 5).mean(0)
    cs = np.stack([k, k])
    w = readers(k)
    assert np.max(abs((w @ k)[:2, 2])) < 1e-9
    a, b = [draw(cs, mode, True, 74, 32768) for mode in ("tail", "random")]
    assert np.all(np.abs(a[:, 2]) > Z*np.sqrt(409))
    np.testing.assert_allclose(a @ w[:2].T, b @ w[:2].T, atol=1e-10)
    missing = draw(cs, "tail", False, 75, 32768)
    assert np.all(np.abs(missing[:, 2]) < Z*np.sqrt(409))
    for obs, present in [(a, True), (missing, False)]:
        np.testing.assert_allclose(obs.T @ obs/len(obs), moments(cs, "tail", present), atol=14)
    with pytest.raises(ValueError):
        train(a, missing, w, 0.)


def test_group_summaries():
    df = read("missing_units")
    assert len(df) == 48*2*2*4
    np.testing.assert_allclose(df.regret, df.theta.abs()*df.wrong, atol=1e-8)
    assert (df[(df.rule == "centered") & (df["mode"] == "random")].bias.abs() < 1e-8).all()
    m, bounds = summarize(df)
    check_table(m, "missing_summary")
    check_table(bounds, "missing_intervals")
    a = df[(df.law == "G") & (df.rule == "direct")].pivot(index="template", columns="mode",
                                                             values="regret")
    np.testing.assert_allclose(a.random, a["tail"], atol=1e-8)
