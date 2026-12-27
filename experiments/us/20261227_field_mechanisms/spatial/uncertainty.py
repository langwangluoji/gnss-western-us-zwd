"""Post hoc sensitivity analysis added after seeing the development diagnostics.

This rereads the same 2019 residuals. The 16 estimates cover two leads, two
distances, two centring choices and two rules. Resample complete verification
months and endpoint squares with replacement and refit all month-fold scales.
These intervals use 12 months of one year, conditional on the six fitted
members and the original site eligibility, and cannot quantify year-to-year
variation or replace an independent evaluation.
"""

from paired import HERE, PLAN, panel, table, get, Blocks, stats
from scales import S, calendar, moments
from resampling import multiplicities
import argparse
import numpy as np
import pandas as pd


def contrasts(x, train):
    """Sufficient statistics have dimensions [draw, month, 5]."""
    fit = train @ x
    n, yy, mm, ym, _ = x.transpose(2, 0, 1)
    den = fit[:, :, 2]
    need = n > 0
    ok = ((~need) | (den > 1e-8)).all(axis=1) & need.any(1)
    valid_denom = np.where(den > 1e-8, den, 1)
    scale = {
        "slope": fit[:, :, 3] / valid_denom,
        "restore": np.sqrt(fit[:, :, 1] / valid_denom),
    }

    def loss(s):
        sse = (yy - 2 * s * ym + s**2 * mm).sum(axis=1)
        assert min(sse) >= -1e-6
        return np.where(
            ok, np.sqrt(np.maximum(0, sse) / np.maximum(1, n.sum(axis=1))), np.nan
        )

    return {k: loss(1) - loss(z) for k, z in scale.items()}


def run(write):
    ts, q, y, labels, keep, valid, density = panel()
    err = np.stack(
        [
            get(S["model"], seed, ts, labels)[0][density == S["references"]]
            for seed in PLAN["seeds"]
        ]
    )
    obs = np.where(valid[..., None], y[:, keep], np.nan).astype(float)
    prediction = obs + err[:, :, :, keep, :]
    i, j = np.triu_indices(len(q), 1)
    d = np.linalg.norm(q[i, :2] - q[j, :2], axis=1) * 1000
    blocks = Blocks(ts, q)
    months = multiplicities(12, blocks.draws, np.random.default_rng(blocks.seed + 3))
    differences = {}
    for h in S["leads"]:
        group, train, _ = calendar(ts, h)
        for low, high in ((0, 25), (25, 150)):
            use = (d > low) & (d <= high)
            a, b = i[use], j[use]
            z = np.stack(
                [
                    moments(
                        obs[group == m, :, h],
                        prediction[..., h][:, :, group == m],
                        a,
                        b,
                    )
                    for m in range(12)
                ],
                axis=1,
            )
            weights, ix = blocks.pair_weights(q, a, b, "endpoints")
            for name, values in zip(("raw", "centred"), z, strict=True):
                sums = np.zeros((weights.shape[1], 12, 5))
                np.add.at(sums, ix, values.swapaxes(0, 1))
                x = (weights @ sums.reshape(len(sums), -1)).reshape(-1, 12, 5)
                x *= months[:, :, None]
                for rule, delta in contrasts(x, train).items():
                    differences[f"h{h}/{low}-{high}/{name}/{rule}"] = delta
    result = stats(differences, simultaneous=list(differences))
    complete = (
        np.isfinite(np.stack(list(differences.values()))[:, 1:]).all(axis=0).sum()
    )
    result["joint_draws"] = complete
    source = pd.read_csv(HERE / "transport.csv").query("height == 'all'")
    source = source.set_index(["h", "lo", "hi", "scale", "rule"])
    for row in result.itertuples():
        lead, bounds, centre, rule = row.name.split("/")
        lo, hi = map(int, bounds.split("-"))
        rec = source.loc[(int(lead[1:]), lo, hi, centre, rule)]
        np.testing.assert_allclose(row.estimate, rec.cv_gain, atol=1e-9)
    assert len(result) == 16
    print(
        result[["name", "estimate", "sim_lo", "sim_hi", "joint_draws"]].to_string(
            index=False
        )
    )
    if write:
        table(HERE / "sensitivity.csv", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    run(p.parse_args().write)
