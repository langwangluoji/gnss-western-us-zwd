"""Specificity of the anti-symmetric direction statistic across disjoint windows."""

import numpy as np
import pandas as pd
import torch as t
from scipy.linalg import cholesky

from motion import evidence
from split_reference import Blocks, bootstrap, indices, input_data, rotate, score
from world import HERE, NOISE, VELOCITY, covariance, spacetime, sha, write_json


def pair_evidence(x, xy):
    # [cases,32,26] => [early/late,A/B,cases,axis]
    pos = t.tensor(xy, dtype=t.float64)
    val = t.tensor(x, dtype=t.float64)
    if pos.ndim == 2:
        pos = pos.expand(len(x), -1, -1)

    def split(a):
        return t.stack([a[:, ::2], a[:, 1::2]])

    epochs = [evidence(split(y), split(pos)).sum(-1) for y in val.split(13, -1)]
    return t.stack(epochs).numpy()


def days(ts, ids, geo, groups, q, train, start):
    out = np.empty((2, 2, len(ids), len(ts), len(q), 2))
    simulated = []
    for j, cols in enumerate(ids.values()):
        xy = geo[cols, :2].astype(float) * 1000
        target = q[:, :2].astype(float) * 1000
        ix = ts[:, None, None] - int(start) + np.arange(-25, 1)
        assert ix.min() >= 0
        raw = train[ix, cols[:, None], 0]
        for i, x in enumerate(raw):
            sel = indices(x[:, -13:], xy, groups[cols], target)
            assert sel is not None
            out[:, :, j, i] = pair_evidence(x[sel], xy[sel])
            if j == i == 0:
                simulated = xy[sel[::28]]
    assert len(simulated) == 8
    return out, simulated


def pairs(value):
    early, late = value
    yield "concurrent", late[0], late[1]
    yield "disjoint", np.concatenate(early, 0), np.concatenate(late[::-1], 0)


def transforms(values):
    yield "quadratic", values
    yield "bounded", np.tanh(np.log(2.0) * values)


def simulate(xy, law, seed, n=512):
    coords = spacetime(xy, np.arange(-25, 1))
    z = np.random.default_rng(seed).normal(size=(n, len(coords)))
    out = []
    for s, noise in zip((1, -1), np.split(z, 2)):
        if law == "gaussian_time":
            dt = coords[:, None, 2] - coords[None, :, 2]
            c = covariance(coords, coords, np.zeros(2), np.inf) * np.exp(
                -0.5 * (dt / 8) ** 2
            )
        else:
            v = VELOCITY * s if law == "moving" else np.zeros(2)
            c = covariance(coords, coords, v)
        c.flat[:: len(c) + 1] += NOISE**2
        y = noise @ cholesky(c, lower=True).T
        out.append(pair_evidence(y.reshape(-1, 32, 26), xy))
    return np.concatenate(out, axis=2)


def controls(sites):
    rows = []
    for law in ("stationary", "moving", "gaussian_time"):
        for j, xy in enumerate(sites):
            fields = simulate(xy, law, [41921, j])
            for key, values in transforms(fields):
                for subset, a, b in pairs(values):
                    # Rotate by a quarter of the 512 independent realizations.
                    # No episode can meet either copy of itself. This balances
                    # the same and opposite signs in the moving control.
                    n = fields.shape[2]
                    perm = np.roll(np.arange(len(a)), n // 4)
                    assert not np.any(perm % n == np.arange(len(a)) % n)
                    row = score(a, b)
                    rows.append(
                        dict(
                            law=law,
                            design=j,
                            transform=key,
                            window=subset,
                            **row,
                            shuffled=score(a, b[perm])["rho"],
                        )
                    )
    return pd.DataFrame(rows)


def observations(z, ts, q):
    block = Blocks(ts, q)
    month = ts.astype("datetime64[h]").astype("datetime64[M]").astype(int) % 12 + 1
    shift = rotate(month)
    rows = []
    for key, values in transforms(z):
        for window, a, b in pairs(values):
            match = bootstrap(a, b, block)
            rot = bootstrap(a, b[:, shift], block)
            for estimand, r in (
                ("aligned", match),
                ("rotated", rot),
                ("excess", match - rot),
            ):
                lo, hi = np.quantile(r[1:], [0.025, 0.975])
                rows.append(
                    dict(
                        transform=key,
                        window=window,
                        metric=estimand,
                        estimate=r[0],
                        lo=lo,
                        hi=hi,
                    )
                )
    df = pd.DataFrame(rows)
    # The concurrent bounded comparison must reproduce the previous panel.
    select = df.query("transform=='bounded' and window=='concurrent'")
    old = pd.read_csv(HERE / "reference/intervals.csv").query(
        "measure=='raw' and split=='interleaved'"
    )
    cols = ["estimate", "lo", "hi"]
    np.testing.assert_allclose(select[cols], old[cols], rtol=1e-9, atol=1e-9)
    return df


def main():
    t.set_num_threads(1)
    data = input_data()
    z, sites = days(*data)
    df = observations(z, data[0], data[4])
    ctrl = controls(sites)
    dest = HERE / "persistence"
    dest.mkdir(exist_ok=True)
    df.to_csv(dest / "observed.csv", float_format="%.12g", index=False)
    ctrl.to_csv(dest / "control.csv", float_format="%.12g", index=False)
    write_json(
        dest / "manifest.json",
        dict(
            sources={
                f: sha(HERE / f)
                for f in (
                    "persistence_design.json",
                    "split_reference.py",
                    "motion.py",
                    "world.py",
                    "persistence.py",
                    "reference/manifest.json",
                )
            },
            tables={f: sha(dest / f) for f in ("observed.csv", "control.csv")},
        ),
    )
    print(df.to_string(index=False))
    print(
        ctrl.groupby(["law", "transform", "window"])[["rho", "shuffled"]]
        .mean()
        .round(4)
    )


if __name__ == "__main__":
    main()
