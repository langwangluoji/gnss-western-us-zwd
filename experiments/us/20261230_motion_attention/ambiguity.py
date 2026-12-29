"""Additional fixed-geometry identification experiment and partial-aperture curve."""

import numpy as np
import pandas as pd
from scipy.special import expit

from panel_motion import SPECS, retrieve
from world import HERE, OUT, VELOCITY, SD, NOISE, covariance, sha, write_json


def cue_corr(axis, s):
    offset = np.r_[54 * np.eye(2)[axis], 3.0]
    cv = covariance(np.zeros((1, 3)), offset[None], s * VELOCITY)
    return float(cv[0, 0] / (SD**2 + NOISE**2))


def pair_ll(x, y, rho):
    return -0.5 * (
        np.log1p(-rho * rho) + (x * x + y * y - 2 * rho * x * y) / (1 - rho * rho)
    )


def fixed_geometry(total):
    """For each target the sign-conditional mean separation is a centered Gaussian.

    On the line Y is independent of S, hence independent of the extra tracer.
    Standardize its squared half-difference before averaging over the targets.
    """
    n = SPECS["cue_episodes"]
    rng = np.random.default_rng(714353)
    s = rng.choice([-1, 1], n)
    sq = total * rng.standard_normal(n) ** 2
    ratios = np.zeros((2, n))
    corr = np.array([[cue_corr(u, j) for j in (1, -1)] for u in (0, 1)])
    records = []
    counts = SPECS["cue_counts"]
    for k in range(max(counts) + 1):
        if k:
            x, eps = rng.normal(size=(2, n))
            for u, (a, b) in enumerate(corr):
                r = np.where(s == 1, a, b)
                y = r * x + np.sqrt(1 - r * r) * eps
                ratios[u] += pair_ll(x, y, a) - pair_ll(x, y, b)
        if k not in counts:
            continue
        for u, (a, b) in enumerate(corr):
            p = expit(ratios[u])
            if u == 1:
                assert np.all(p == 0.5)
            # Normalized squared regret to the known-sign estimate.
            loss = 4 * p * (1 - p)
            hard = 4 * np.minimum(p, 1 - p)
            measured = (2 * p - 1 - s) ** 2 * sq
            wait = total * loss.mean()
            independent = measured.mean()
            resid = measured - total * loss
            se = resid.std(ddof=1) / np.sqrt(n)
            if abs(wait - independent) > 6 * se + 1e-9:
                raise ArithmeticError("cue identity failed")
            records.append(
                dict(
                    axis=("along", "across")[u],
                    pairs=k,
                    sd_samples=n,
                    corr_pos=a,
                    corr_neg=b,
                    accuracy=np.maximum(p, 1 - p).mean(),
                    accuracy_empirical=np.where(
                        p == 0.5, 0.5, (p > 0.5) == (s > 0)
                    ).mean(),
                    equal=total,
                    map=total * hard.mean(),
                    posterior=wait,
                    direct=independent,
                    difference_se=se,
                    gain=total - wait,
                )
            )
    return pd.DataFrame(records)


def width_rows(keys, r):
    records = []
    for i, (_, template, width, gap) in enumerate(keys):
        p = r["p"][i]
        sign = r["sign"][i]
        q = r["gate"][i]
        for h in (0, 6):
            d = r["expert_delta"][i, :, 2:, h]
            post = r["post"][i, :, 2:, h]
            linear = r["linear"][i, :, 2:, h]
            known = r["known_var"][i, 2:, h].mean()
            total = r["lin_var"][i, 2:, h].mean() - known
            separation = np.mean(d * d, axis=1)
            ambiguity = p * (1 - p) * separation
            gain = np.mean((post - linear) ** 2, axis=1)
            hard = (p - (p >= 0.5)) ** 2 * separation
            gate = np.mean((p[:, None] - q) ** 2, axis=1) * separation
            row = dict(
                template=template,
                width=width,
                mask=gap,
                h=h,
                evidence=np.maximum(p, 1 - p).mean(),
                gate_accuracy=np.where(
                    q == 0.5, 0.5, (q > 0.5) == (sign[:, None] > 0)
                ).mean(),
                known=known,
                total=total,
                ambiguous=ambiguity.mean(),
                observable=gain.mean(),
                hard=hard.mean(),
                equal=np.mean((p - 0.5) ** 2 * separation),
                gate=gate.mean(),
                residual=total - ambiguity.mean() - gain.mean(),
            )
            records.append(row)
    return pd.DataFrame(records)


def main():
    keys, r = retrieve("width")
    df = width_rows(keys, r)
    avg = df.groupby(["width", "h"]).mean(numeric_only=True).drop(columns="template")
    se = (
        df.groupby(["template", "width", "h"])
        .mean(numeric_only=True)
        .groupby(["width", "h"])
        .sem()
    )
    for col in ("observable", "ambiguous", "total", "residual", "gate", "evidence"):
        avg[col + "_se"] = se[col]
    cue = fixed_geometry(avg.loc[(0.0, 0), "total"])
    assert abs(avg.loc[(0.0, 0), "observable"]) < 1.0e-18
    assert avg.loc[(0.0, 0), "evidence"] == 0.5
    out = HERE / "ambiguity"
    out.mkdir(exist_ok=True)
    df.to_csv(OUT / "panels/width_oracle.csv", index=False, float_format="%.16g")
    avg.to_csv(out / "width.csv", float_format="%.12g")
    cue.to_csv(out / "cue.csv", index=False, float_format="%.12g")
    write_json(
        out / "manifest.json",
        dict(
            sources={
                k: sha(HERE / k)
                for k in (
                    "ambiguity_design.json",
                    "ambiguity.py",
                    "panel_motion.py",
                    "world.py",
                    "mechanism/gate.json",
                )
            },
            raw=sha(OUT / "panels/width.npz"),
            tables={k: sha(out / k) for k in ("width.csv", "cue.csv")},
        ),
    )
    print(
        avg.xs(0, level=1)[
            ["evidence", "total", "ambiguous", "observable", "gate"]
        ].round(5)
    )
    print(
        cue.query("axis=='along'")[
            [
                "pairs",
                "accuracy",
                "equal",
                "map",
                "posterior",
                "direct",
                "difference_se",
            ]
        ].round(5)
    )


if __name__ == "__main__":
    main()
