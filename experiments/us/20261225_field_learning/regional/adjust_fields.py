"""Estimate convex output layers without opening evaluation outcomes."""

import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd

from frames import (
    BASE,
    LOCAL,
    MEMBERS,
    REGIONS,
    START,
    FIRST,
    reference,
    context,
    folds,
    timeline,
    labels,
    table,
    read,
    digest,
    save,
)
from domain import STORE, inputs
from local_kriging import HERE as KRIGING
from wide import DEST as WIDE, sweep, spec
from western_inputs import NATIVE, original, BEGIN, mask
from reliability import estimate, covariates, EXPERTS

OUTPUT = LOCAL / "layers_sqp"
WESTERN = ("west",)
PARAMETERS = "blend scalar geometry context".split()


def series(region):
    if region == "west":
        g, z, group, ts = original()
        return g, z, group, ts, BEGIN, inputs()
    g, _, z = reference(region)
    data = context(region)[0]
    return (
        data["g"].astype(float),
        z[: FIRST - START],
        folds(region),
        timeline("2021"),
        START,
        data,
    )


def available(year):
    d = year
    g = d["g"].astype(float)
    q = d["q"].astype(float)
    x = d["z"][d["ts"] - d["start"]].astype(float)
    return g, q, x


def folds_for(r):
    data = series(r)
    g, z, group, ts, start, deploy = data
    obs = labels(z, ts, start)
    grid = pd.read_csv(BASE / "wide_screen.csv", float_precision="round_trip")
    # Solve with the exact parameters used before decimal rounding in the public table.
    from wide import candidates

    chosen = grid[grid.region == r].reset_index(drop=True)
    assert len(chosen) == 604 and chosen.wide.sum() == chosen.narrow.sum() == 1
    exact = candidates()
    keys = [spec(exact.iloc[chosen.index[chosen[k]][0]]) for k in ("narrow", "wide")]
    cv = np.full((*obs.shape[:2], 2), np.nan)
    aux = np.full((*obs.shape[:2], 3), np.nan)
    for v in range(8):
        if r == "west":
            d, ix, ids = mask(g, z, group, ts, v)
        else:
            d, ix, ids = context(r, v)
        geo, q, x = available(d)
        assert not np.isfinite(x[:, ids]).any()
        np.testing.assert_array_equal(ids, np.flatnonzero(group == v))
        cv[np.ix_(ix, ids)] = sweep(geo, q, x, keys)
        aux[np.ix_(ix, ids)] = covariates(geo, q, x)
    # Missing inputs invalidate every comparison at the affected pseudo-query and time.
    obs = np.where(np.isfinite(cv[:, :, :1]), obs, np.nan)
    p = WIDE / f"{r}.npz"
    assert (
        digest(p)
        == pd.read_csv(BASE / "wide_index.csv").set_index("region").loc[r, "forecasts"]
    )
    with np.load(p) as a:
        np.testing.assert_array_equal(a["ts"], deploy["ts"])
        current = np.stack([a["local"], a["wide"]], -1)
    keep = np.isfinite(obs[:, :, 0]).sum(0) >= 60
    reference_rmse = np.sqrt(np.nanmean((cv[:, keep] - obs[:, keep, :1]) ** 2, 0)).mean(
        0
    )
    expected = np.array([chosen[chosen[k]].score.item() for k in ("narrow", "wide")])
    np.testing.assert_allclose(reference_rmse, expected, atol=1e-8, rtol=0)
    if r != "west":
        with np.load(KRIGING / f"{r}.npz") as a:
            np.testing.assert_allclose(a["cv"], cv[..., 0], equal_nan=True, atol=1e-8)
            np.testing.assert_allclose(a["local"], current[..., 0], atol=1e-8)
            # Use the original narrow solution in the original scalar experiment.
            cv[..., 0] = a["cv"]
            current[..., 0] = a["local"]
    return (obs, aux, cv), (deploy["ts"], covariates(*available(deploy)), current)


def neural(reg, seed, ts):
    if reg == "west":
        files = pd.read_csv(BASE / "native_index.csv").set_index("seed").loc[seed]
        path = STORE / "predicted" / f"full_relative_{seed}.npz"
        other = NATIVE / f"native_{seed}.npz"
        assert digest(path) == files.test and digest(other) == files.cv
        with np.load(other) as data:
            cv = data["cv"].astype(float)
        with np.load(path) as data:
            issued = data["p"].astype(float)
        return cv, issued
    path = LOCAL / "issued" / reg / f"relative_aligned_{seed}.npz"
    info = read(path.with_suffix(".json"))
    assert info["seed"] == seed and info["data"] == digest(path)
    with np.load(path) as data:
        np.testing.assert_array_equal(data["ts"], ts)
        return data["cv"].astype(float), data["p"].astype(float)


def fit_combination(training, test, hidden, plain):
    y, x, cv = training
    ts, now, krig = test
    assert y.shape == hidden.shape and plain.shape == (len(ts), len(now[0]), 7)
    assert np.isfinite(plain).all() and np.isfinite(krig).all()
    assert np.isfinite(hidden[np.isfinite(y)]).all()
    result = {
        "half": 0.5 * (plain + krig[..., :1]),
        "half_wide": 0.5 * (plain + krig[..., 1:]),
    }
    result.update({tag: np.zeros_like(plain) for tag in PARAMETERS})
    rows = []
    designs = []
    for lead in range(7):
        a = None
        for kind, kernel, dimension in (
            ("blend", 0, 0),
            ("scalar", 1, 0),
            ("geometry", 1, 2),
            ("context", 1, 4),
        ):
            m = estimate(
                y[..., lead],
                cv[..., kernel],
                hidden[..., lead],
                x,
                dimension,
                None if dimension == 0 else a,
            )
            if kind == "scalar":
                a = float(m.coefficient[0])
            p, weights = m.apply(now, krig[..., kernel], plain[..., lead])
            result[kind][..., lead] = p
            w0, w1, w2 = np.quantile(weights, [0.1, 0.5, 0.9])
            rows.append(
                dict(
                    lead=lead,
                    layer=kind,
                    sites=m.sites,
                    records=m.observations,
                    risk=m.estimate,
                    penalized=m.penalized,
                    gradient=m.gradient,
                    gap_mm=m.gap,
                    iterations=m.iterations,
                    parameters=len(m.coefficient),
                    neural_mean=weights.mean(),
                    neural_p10=w0,
                    neural_median=w1,
                    neural_p90=w2,
                    share_below_half=(weights < 0.5).mean(),
                )
            )
            for j, coef in enumerate(m.coefficient):
                designs.append(
                    dict(
                        layer=kind,
                        lead=lead,
                        corner="c"
                        + (format(j, f"0{dimension}b") if dimension else "0"),
                        neural_weight=coef,
                    )
                )
    return result, pd.DataFrame(rows), pd.DataFrame(designs)


def output(r):
    tic = time.monotonic()
    training, test = folds_for(r)
    rows = []
    coefs = []
    files = []
    for seed in MEMBERS:
        ts = test[0]
        hidden, plain = neural(r, seed, ts)
        result, scores, params = fit_combination(training, test, hidden, plain)
        assert set(result) == set(EXPERTS + ("blend", "half"))
        path = OUTPUT / r / f"{seed}.npz"
        sha = save(path, ts=ts, **result)
        files.append(
            dict(
                region=r,
                seed=seed,
                data=sha,
                issues=len(ts),
                sites=plain.shape[1],
                gate=digest(BASE / "reliability.py"),
                issue=digest(Path(__file__)),
            )
        )
        rows.append(scores.assign(region=r, seed=seed))
        coefs.append(params.assign(region=r, seed=seed))
    data = pd.concat(rows, ignore_index=True)
    print(
        r,
        round(time.monotonic() - tic, 1),
        data[data.lead == 0].groupby("layer").risk.mean().round(4).to_dict(),
        float(data.gradient.max()),
        flush=True,
    )
    return data, pd.concat(coefs, ignore_index=True), pd.DataFrame(files)


def main(regions, suffix):
    if (LOCAL / "target").exists() or (STORE / "verification").exists():
        raise RuntimeError("Fit before evaluation.")
    for tag, items in zip(("fit", "coefficients", "index"), zip(*map(output, regions))):
        table(BASE / f"layers_{tag}_{suffix}.csv", pd.concat(items, ignore_index=True))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("area", choices=["external", "western"])
    cmd = cli.parse_args()
    main(REGIONS if cmd.area == "external" else WESTERN, cmd.area)
