"""Release checks for site choices with post-training readers and paired controls."""
import numpy as np

from diagnostics import check_table, read, regret
from paired import analyze
from variance import evaluate, summarize, moments
from asymmetry import panel


def test_asymmetric_query_changes_the_estimand():
    df = panel().set_index(["law", "query_km"])
    assert abs(df.loc[("M", 0), "E_X"]) < 1e-10
    for law, q in [("G", 1), ("M", 5)]:
        case = df.loc[(law, q)]
        assert case.E_V < 0 < case.E_unadjusted
        np.testing.assert_allclose(case.E_unadjusted+case.E_X, case.E_V)


def test_coefficients_and_choice():
    training, testing = read("paired_train"), read("paired_units")
    assert len(training) == 4*64 and len(testing) == 4*96*5
    assert set(training.template).isdisjoint(testing.template)
    summary, coeff, intervals = analyze(training, testing)
    check_table(summary, "paired_summary")
    check_table(coeff, "paired_coefficients")
    check_table(intervals, "paired_intervals")
    for (law, arch), weights in coeff.groupby(["law", "arch"]):
        assert weights.set_index("rate").rate_only.loc["1"] > 0
        assert weights.set_index("rate").rate_only.loc["full"] < 0
        if law == "M":
            u = summary[(summary.arch == arch) & (summary.law == law) & (summary.control == "linear")]
            assert u.set_index("rates").near_rate.loc["1"] == 0
            assert u.set_index("rates").near_rate.loc["full"] == 1


def test_independent_geometry_panel():
    # This panel is different from the 96 geometries used in resolution.py.
    tab = read("rate_units")
    df = tab[tab.arch == "graph"].melt(
        ["law", "template", "rate"], ["oracle_near", "oracle_far"],
        var_name="side", value_name="with_B").rename(columns={"rate": "bits"})
    df.side = df.side.str.removeprefix("oracle_")
    result = regret(df)
    assert result[result.rates == "ends"].set_index("law").positive.to_dict() == {"G": 32, "M": 93}


def test_control_and_evaluation_separation():
    rng = np.random.default_rng(6251)
    x = rng.normal(size=(3, 256, 5))
    v = 2*x
    metric = moments(v, x)
    np.testing.assert_allclose(metric[:, :, 2]/metric[:, :, 1], 2)
    a = evaluate(v, x, 2, 32)
    assert np.all(a[:, :, 2] == 0)
    v[:, 128:] += 12
    x[:, 128:] += 23
    b = evaluate(v, x, 2, 32)
    np.testing.assert_array_equal(a[:, :, :3], b[:, :, :3])
    np.testing.assert_allclose(b[:, :, 3]-a[:, :, 3], 12)


def test_published_variance():
    cal, test = read("variance_cal"), read("variance_units")
    assert len(cal) == 4*16*5 and len(test) == 4*48*5
    assert set(test.template).isdisjoint(cal.template)
    for size in (32, 128, 512):
        for rule in ("plain", "paired", "adjusted"):
            p = test[f"{rule}_{size}"]
            assert p.between(0, 1).all()
            np.testing.assert_array_equal((p*4096/size) % 1, 0)
        np.testing.assert_array_equal(test.cost_32, test[f"cost_{size}"])
    metrics, effects = summarize(cal, test)
    check_table(metrics, "variance_summary")
    check_table(effects, "variance_intervals")
