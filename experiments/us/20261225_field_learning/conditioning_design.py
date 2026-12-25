"""Prediction-only diagnostics of report updates at all requested coordinates.

These unmasked summaries include unavailable verification hours and therefore
must not be combined with held-out errors as if they shared a denominator.
"""

import numpy as np
import pandas as pd

import condition_scores as score
from conditioning import INDEX, MODES, ANALYTIC
from domain import HERE, read, table


def describe(raw):
    if raw.shape[:2] != (len(MODES), 2) or raw.ndim != 5:
        raise ValueError("Expected method x moment x issue x query x lead")
    mu, sd = raw[:, 0], raw[:, 1]
    if not (np.isfinite(mu).all() and np.isfinite(sd).all() and sd.min() > 0):
        raise ValueError("Invalid issued forecasts")
    for k in range(mu.shape[-1]):
        start = mu[0, ..., k]
        before = sd[0, ..., k] ** 2
        for i, tag in enumerate(MODES):
            step = mu[i, ..., k] - start
            variance = sd[i, ..., k] ** 2
            delta = before - variance
            if tag in ANALYTIC and delta.min() < -1e-9:
                raise ArithmeticError("Analytic variance increase")
            yield dict(
                method=tag,
                lead=k,
                requests=start.size,
                mean_change=step.mean(),
                movement=np.mean(step**2),
                variance=variance.mean(),
                variance_drop=delta.mean(),
                fraction_increased=np.mean(delta < -1e-9),
                movement_minus_drop=np.mean(step**2 - delta),
                distance2_to_current=np.mean(
                    (mu[i, ..., k] - mu[MODES.index("current"), ..., k]) ** 2
                ),
            )


def main():
    score.evidence()
    rows = []
    for item in read(INDEX)["runs"]:
        name = item["layout"]
        policy = name.split("_48_")[0]
        seed = item["seed"]
        for row in describe(score.load(name, seed)):
            rows.append(dict(policy=policy, layout=name, seed=seed, **row))
    out = pd.DataFrame(rows)
    assert len(out) == 16 * 7 * 8 and out.requests.eq(669 * 150).all()
    group = out.groupby(["policy", "lead", "method"], sort=False)
    assert group.size().eq(8).all()
    a = out[out.lead.eq(0)].set_index(["layout", "seed", "method"])
    for tag in ("spectral", "reverse"):
        for col in ("movement", "variance_drop"):
            np.testing.assert_allclose(
                a[col].xs("field", level=2), a[col].xs(tag, level=2),
                atol=1e-10, rtol=0,
            )
    table(HERE / "conditioning_design.csv", out)
    print(group.mean(numeric_only=True).loc[(slice(None), [0, 6], slice(None)),
          ["variance", "movement", "variance_drop", "fraction_increased"]].round(4).to_string())


if __name__ == "__main__":
    main()
