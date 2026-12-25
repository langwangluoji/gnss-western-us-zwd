import numpy as np
from persistence import evaluate
from test_points import fake


def test_decomposition():
    sample, y, lat, reader = fake()
    simple, common = evaluate(
        sample, y, lat, ["111", "continued"], reader=reader, draws=125
    )
    assert simple.sim_lo.notna().sum() == 6 and simple.sim_hi.notna().sum() == 6
    for tag in ("111", "continued"):
        for lead in (1, 4, 6):
            approx = (
                common[(common.model == tag) & (common.lead == lead)]
                .set_index("name")
                .estimate
            )
            np.testing.assert_allclose(approx.gain, approx.alignment + approx.initial)
            np.testing.assert_allclose(approx.gain, approx.hold - approx.forecast)
            initial = []
            change = []
            full = []
            for seed, x in reader(tag, lat):
                take = np.isfinite(y[:, :, 0]) & np.isfinite(y[:, :, lead])
                ok = take.sum(0) >= 120
                true = y[:, ok, lead] - y[:, ok, 0]
                pred = x[:, ok, lead] - x[:, ok, 0]
                start = x[:, ok, 0] - y[:, ok, 0]
                observed = np.isfinite(y[:, :, lead]).sum(0) >= 120
                full.append(
                    np.sqrt(
                        np.nanmean((x[:, observed, 0] - y[:, observed, lead]) ** 2, 0)
                    ).mean()
                )

                def error(e):
                    return np.sqrt(
                        np.nanmean(np.where(take[:, ok], e**2, np.nan), axis=0)
                    )

                den = error(start - true) + error(start - true + pred)
                initial.append(
                    np.mean(
                        -2
                        * np.nanmean(np.where(take[:, ok], pred * start, np.nan), 0)
                        / den
                    )
                )
                change.append(np.mean(error(true) - error(true - pred)))
            np.testing.assert_allclose(approx.initial, np.mean(initial), atol=1.0e-11)
            np.testing.assert_allclose(
                approx.change_gain, np.mean(change), atol=1.0e-11
            )
            np.testing.assert_allclose(
                np.mean(full),
                simple[(simple.model == tag) & (simple.lead == lead)].hold.item(),
            )
