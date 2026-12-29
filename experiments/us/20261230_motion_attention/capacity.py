"""Functional class risks in the one-tracer experiment, by independent quadratures."""

import numpy as np
import pandas as pd
from scipy.special import roots_hermitenorm, roots_legendre, expit

from ambiguity import cue_corr, pair_ll
from world import HERE, sha, write_json

DEST = HERE / "capacity"


def twice_channel(x, y, rho):
    """Uniformly attend to [z, z²]. Decode without station labels."""
    m = (x + y) / 2
    s = (x * x + y * y) / 2
    product = 2 * m**2 - s
    return -0.5 * np.log1p(-(rho**2)) - (s - rho * product) / (1 - rho**2)


def projected(z, r1, r2, t):
    a = 1 + t * r1
    b = 1 + t * r2
    return np.tanh(0.25 * (np.log(b / a) + z**2 * (1 / b - 1 / a)))


def moments(x, y, w, r1, r2):
    a = pair_ll(x, y, r1)
    b = pair_ll(x, y, r2)
    g = np.tanh((a - b) / 2)
    read = np.tanh((twice_channel(x, y, r1) - twice_channel(x, y, r2)) / 2)
    np.testing.assert_allclose(g, read, atol=1.0e-12)
    c, d = pair_ll(x, -y, r1), pair_ll(x, -y, r2)
    flip = np.tanh((c - d) / 2)
    # Conditional probability of the observed product sign given both magnitudes.
    p = expit(np.logaddexp(a, b) - np.logaddexp(c, d))
    parity = p * (1 - p) * (g - flip) ** 2
    mag = p * g + (1 - p) * flip
    out = {
        "full": np.sum(w * (1 - g * g)),
        "parity": np.sum(w * parity),
        "magnitude": np.sum(w * (1 - mag**2)),
        "two_channel": np.sum(w * (1 - read**2)),
    }
    for t, name in [(1, "sum"), (-1, "difference")]:
        v = projected((x + t * y) / np.sqrt(2), r1, r2, t)
        out[name] = np.sum(w * (1 - v * v))
    return out


def hermite(r1, r2, n):
    z, w = roots_hermitenorm(n)
    w = w / np.sqrt(2 * np.pi)
    total = {}
    for rho in (r1, r2):
        u = z[:, None] * np.sqrt(1 + rho)
        v = z[None, :] * np.sqrt(1 - rho)
        a = moments(
            (u + v) / np.sqrt(2),
            (u - v) / np.sqrt(2),
            w[:, None] * w[None, :] / 2,
            r1,
            r2,
        )
        for k, r in a.items():
            total[k] = total.get(k, 0.0) + r
    for t, k in [(1, "sum"), (-1, "difference")]:
        scalar = (
            sum(
                np.dot(w, 1 - projected(z * np.sqrt(1 + t * r), r1, r2, t) ** 2)
                for r in (r1, r2)
            )
            / 2
        )
        np.testing.assert_allclose(total[k], scalar, atol=5e-13, rtol=0)
    return total


def cartesian(r1, r2, n):
    """Fixed finite box in the original coordinates with independent weights."""
    z, w = roots_legendre(n)
    x, y = 10 * z[:, None], 10 * z[None, :]
    p = (np.exp(pair_ll(x, y, r1)) + np.exp(pair_ll(x, y, r2))) / (4 * np.pi)
    weight = 100 * w[:, None] * w[None, :] * p
    np.testing.assert_allclose(weight.sum(), 1, atol=1e-11, rtol=0)
    return moments(x, y, weight, r1, r2)


def compute():
    old = pd.read_csv(HERE / "ambiguity/cue.csv").query("pairs==1").set_index("axis")
    rows = []
    checks = []
    for i, axis in enumerate(("along", "across")):
        a, b = (cue_corr(i, s) for s in (1, -1))
        base = old.loc[axis, "equal"]
        np.testing.assert_allclose(
            [a, b], old.loc[axis, ["corr_pos", "corr_neg"]].values, atol=1e-10
        )
        h = hermite(a, b, 384)
        c = cartesian(a, b, 480)
        delta = max(abs(h[k] - c[k]) for k in h)
        np.testing.assert_allclose(
            list(h.values()), list(c.values()), atol=1e-7, rtol=0
        )
        np.testing.assert_allclose(h["full"] + h["parity"], h["magnitude"], atol=1e-7)
        np.testing.assert_allclose(h["full"], h["two_channel"], atol=1e-14)
        assert abs(base * h["full"] - old.loc[axis, "posterior"]) < 0.2
        if i == 0:
            assert h["full"] < h["difference"] < h["sum"] < 1 and h["parity"] > 0
        else:
            assert h["parity"] == 0 and abs(h["full"] - 1) < 1e-12
        checks.append(
            dict(
                axis=axis,
                rho_plus=a,
                rho_minus=b,
                abs_error=delta,
                parity_mm2=base * h["parity"],
                prior_simulated=old.loc[axis, "posterior"],
            )
        )
        for label, value in {
            "none": 1.0,
            "magnitude": h["magnitude"],
            "scalar_ratio_monotone_bound": h["full"] + 0.5 * h["parity"],
            "positive_projection": h["sum"],
            "signed_projection": h["difference"],
            "two_channel": h["two_channel"],
            "posterior": h["full"],
        }.items():
            for mask, joint in (
                ("complete", 1.0),
                ("coincident", 0.5),
                ("independent", 0.25),
                ("alternating", 0.0),
            ):
                cost = base * (1 - joint + joint * value)
                rows.append(
                    dict(
                        axis=axis,
                        read=label,
                        mask=mask,
                        joint=joint,
                        expected_reports=2 if joint == 1 else 1,
                        cost_mm2=cost,
                        excess_mm2=base * joint * (value - h["full"]),
                        gain_mm2=base - cost,
                    )
                )
    return pd.DataFrame(rows), pd.DataFrame(checks)


if __name__ == "__main__":
    table, quality = compute()
    DEST.mkdir(exist_ok=True)
    for name, df in [("risks", table), ("quadrature", quality)]:
        df.to_csv(DEST / f"{name}.csv", index=False, float_format="%.15g")
    write_json(
        DEST / "manifest.json",
        dict(
            sources={
                k: sha(HERE / k)
                for k in (
                    "attention_capacity_plan.json",
                    "capacity.py",
                    "ambiguity.py",
                    "ambiguity/cue.csv",
                    "world.py",
                )
            },
            tables={k: sha(DEST / k) for k in ("risks.csv", "quadrature.csv")},
            unit="Current off-axis average costs in synthetic mm² above a sign-known estimator. The scalar ratio row is only a lower bound; it permits monotone decoding. Projection rows use arbitrary decoders.",
        ),
    )
    print(
        table.query("axis=='along' and mask=='complete'")
        .round(6)
        .to_string(index=False)
    )
    print(quality.to_string(index=False))
