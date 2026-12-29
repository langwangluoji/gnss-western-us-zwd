"""Covariance family with one inversion of observed training moments per run."""

import argparse
from itertools import product
import json
from unittest.mock import patch

import numpy as np
import pandas as pd

from cubic import right
import fit_motion
import matched_field
from posterior_integral import risk
from world import CASES, HERE, MEAN, VELOCITY, blocks, layout, sha, write_json

DEST = HERE / "moments"
FILES = (
    "moment_design.json",
    "training_moments.py",
    "world.py",
    "fit_motion.py",
    "matched_field.py",
    "matched_design.json",
    "matched/runs.json",
    "matched/means.csv",
    "protocol.json",
    "posterior_integral.py",
    "cubic.py",
)
SEEDS = (17, 42)
AXIS_SPEED = 18.0


def invert(v, d1, d2, noisy):
    """All four arguments are empirical moments. Fail rather than clip invalid inputs."""
    if not (v > d2 > d1 > 0 and noisy >= d1):
        raise ValueError("invalid semivariance ordering")
    r1, r2 = 1 - d1 / v, 1 - d2 / v
    if not (0 < r2 / r1**2 < 1):
        raise ValueError("no positive finite translating range")
    q = np.sqrt(1 - r2 / r1**2)
    alpha = q / (1 - q)
    decay = np.log1p(alpha) - alpha - np.log(r1)
    if not decay > 0:
        raise ValueError("no positive finite lifetime")
    return dict(
        length=np.sqrt(3) * AXIS_SPEED / alpha,
        lifetime=1 / decay,
        noise_variance=noisy - d1,
    )


def estimate(obs, target):
    obs, target = obs.astype(float), target.astype(float)

    def variogram(x, lag):
        return np.nanmean((x[..., lag:] - x[..., :-lag]) ** 2) * 0.5

    v = target.var()
    d1, d2 = (variogram(target, k) for k in (1, 2))
    noisy = variogram(obs, 1)
    values = dict(mean=target.mean(), variance=v, d1=d1, d2=d2, noisy=noisy)
    try:
        return values | invert(v, d1, d2, noisy) | dict(status="ok")
    except ValueError as exc:
        return values | dict(status=str(exc))


def training():
    runs = json.loads((HERE / "matched/runs.json").read_bytes())
    rows = []
    for law, seed in product(("M", "G"), SEEDS):
        source = (
            fit_motion.training_cases if law == "M" else matched_field.gaussian_training
        )
        with patch.object(fit_motion, "training_cases", source):
            data, digest = fit_motion.data(seed, device="cpu")
        hashes = [r["train"] for r in runs if (r["law"], r["seed"]) == (law, seed)]
        assert hashes == [digest] * 6
        obs, target = data[0].numpy(), data[-1].numpy()
        assert obs.shape == (32000, 16, 13) and target.shape == (32000, 8, 7)
        assert np.isfinite(obs).sum() == 32000 * 132 and np.isfinite(target).all()
        rows.append(dict(law=law, seed=seed, train=digest) | estimate(obs, target))
    return pd.DataFrame(rows)


def estimated_blocks(g, row):
    """Only the declared axis, family and speed are supplied to the fitted readout."""
    x, y = g.locations()

    def kernel(u, w):
        dx, dy, dt = np.moveaxis(u[:, None] - w[None, :], -1, 0)
        out = np.zeros_like(dx)
        for speed in (AXIS_SPEED, -AXIS_SPEED):
            d = np.hypot(dx - dt * speed, dy) * (np.sqrt(3) / row.length)
            out += (1 + d) * np.exp(-d - np.abs(dt) / row.lifetime)
        return out * (0.5 * row.variance)

    c = kernel(x, x)
    c.flat[:: len(c) + 1] += row.noise_variance
    return c, kernel(y, x)


def filters():
    for h in (0, 6):
        p = np.eye(56)[h::7]
        yield h, "point", p
        yield h, "pair", p[::2] - p[1::2]


def decompose(c, b, t, lin, f, mu, v):
    """Per-output deviation from best linear, checked by a direct risk calculation."""
    delta = v @ (f - lin)
    bias = (mu - MEAN) * (v @ (1 - f.sum(1)))
    intercept = np.mean(bias**2)
    deviation = np.sum((delta @ c) * delta) / len(v)
    linear = np.trace(v @ (t - lin @ b.T) @ v.T) / len(v)
    direct = t - f @ b.T - b @ f.T + f @ c @ f.T
    gap = np.trace(v @ direct @ v.T) / len(v) - linear
    np.testing.assert_allclose(gap, deviation, atol=1e-10)
    return dict(
        linear=linear,
        intercept=intercept,
        weights=deviation,
        above_linear=intercept + deviation,
        check=abs(gap - deviation),
    )


def evaluate(estimates):
    rows = []
    for k, (geo, gap) in product(range(500, 524), CASES):
        g = layout(k, geo, gap)
        (c, b, t) = [
            0.5 * (plus + minus)
            for plus, minus in zip(
                blocks(g, VELOCITY), blocks(g, -VELOCITY), strict=True
            )
        ]
        lin = right(b, c)
        for_eval = risk(g)
        for r in estimates.query("status=='ok'").itertuples():
            cfit, bfit = estimated_blocks(g, r)
            f = right(bfit, cfit)
            for (h, output, transform), q in zip(filters(), for_eval, strict=True):
                assert (h, output) == (q["h"], q["target"])
                rec = decompose(c, b, t, lin, f, r.mean, transform)
                np.testing.assert_allclose(rec["linear"], q["linear"], atol=1e-10)
                gain = q["gain"] if r.law == "M" else 0.0
                rows.append(
                    dict(
                        law=r.law,
                        seed=r.seed,
                        template=k,
                        layout=geo,
                        mask=gap,
                        output=output,
                        h=h,
                        gain=gain,
                        excess=rec["above_linear"] + gain,
                    )
                    | rec
                )
    units = pd.DataFrame(rows)
    assert len(units) == 768 * estimates.status.eq("ok").sum()
    keys = ["law", "seed", "output", "h"]
    means = units.groupby(keys, as_index=False)[
        ["linear", "intercept", "weights", "above_linear", "gain", "excess"]
    ].mean()
    net = (
        pd.read_csv(HERE / "matched/means.csv")
        .query("fit==test and arm=='signed'")
        .rename(columns={"fit": "law"})
        .pivot(index=keys, columns="backbone", values="excess")
        .rename(columns={"111": "graph_S", "attention": "transformer_S"})
    )
    summary = means.merge(net, on=keys, validate="one_to_one")
    assert len(means) == len(summary)
    return units, summary


def verify_or_write(dest, files, tables, check, scope):
    path = dest / "manifest.json"
    src = {k: sha(HERE / k) for k in files}
    if check or path.exists():
        meta = json.loads(path.read_bytes())
        assert src == meta["sources"] and set(tables) == set(meta["tables"])
        for name, t in tables.items():
            assert sha(dest / name) == meta["tables"][name]
            pd.testing.assert_frame_equal(
                pd.read_csv(dest / name),
                t,
                check_dtype=False,
                check_exact=False,
                rtol=1e-8,
                atol=1e-9,
            )
    else:
        dest.mkdir(exist_ok=True)
        for name, t in tables.items():
            t.to_csv(
                dest / name, index=False, float_format="%.15g", lineterminator="\n"
            )
        write_json(
            path,
            dict(sources=src, tables={k: sha(dest / k) for k in tables}, scope=scope),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    check = p.parse_args().verify
    est = training()
    print(est.drop(columns="train").to_string(index=False))
    tables = {"estimates.csv": est}
    if est.status.eq("ok").any():
        units, means = evaluate(est)
        print(means.query("output=='point' and h==0").to_string(index=False))
        print("largest risk discrepancy", units.check.max())
        tables.update({"units.csv": units, "means.csv": means})
    verify_or_write(
        DEST,
        FILES,
        tables,
        check,
        "Same synthetic training arrays. Strong known covariance family, velocity candidates and noise-free query labels. No tested GNSS estimator.",
    )


if __name__ == "__main__":
    main()
