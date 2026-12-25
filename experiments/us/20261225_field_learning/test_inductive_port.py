import numpy as np

from inductive_port import evaluate, OTHERS
from resampling import Blocks, Macro


def test_lead_zero_reduction():
    rng = np.random.default_rng(510)
    sample = dict(q=rng.normal(size=(9, 8)), ts=np.arange(610) * 6)
    y = rng.normal(size=(610, 9, 7))
    y[:511, 0] = np.nan
    y[2:-3:4, 3] = np.nan
    b = Blocks(sample["ts"], sample["q"], draws=100)
    macro = Macro(b, np.isfinite(y), 120)
    values = []
    expected = []
    for k in ("ig_raw", "ig_lift", "ig_raw_third", "ig_lift_third", *OTHERS):
        pair = []
        for seed in (17, 42):
            pred = rng.normal(size=y.shape)
            values.append((k, seed, pred[..., 0]))
            pair.append(macro.evaluate(pred - y)[:, :, 0, 0])
        expected.append(np.mean(pair, axis=0))
    df, stats = evaluate(sample, y[..., 0], values, draws=100)
    assert (df.sites == 8).all()
    assert (df.records == np.isfinite(y[:, 1:, 0]).sum()).all()
    for mode, kind in enumerate(("two_way", "time")):
        vals = stats[stats.sampling == kind].set_index("name")
        for name, delta in [
            ("ig_raw", expected[0]),
            ("ig_lift_third-ig_lift", expected[3] - expected[1]),
            ("111-ig_raw", expected[4] - expected[0]),
        ]:
            np.testing.assert_allclose(
                vals.loc[name, ["estimate", "lo", "hi"]].to_numpy(float),
                np.r_[delta[0, mode], np.quantile(delta[1:, mode], [0.025, 0.975])],
                atol=1e-12,
            )
