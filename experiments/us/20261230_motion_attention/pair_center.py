"""Pairwise common-time centering sensitivity. No change to any fitted network."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import torch as t

from world import HERE, sha, write_json

spec = importlib.util.spec_from_file_location(
    "local_persistence", Path(__file__).with_name("persistence.py")
)
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


def common(raw, xy):
    ok = raw.isfinite().double()
    v = ((raw - 80) / 20).nan_to_num()

    def tr(a):
        return a.transpose(-1, -2)

    means = (v @ tr(ok)) / (ok @ tr(ok)).clamp_min(1)
    off = (xy.unsqueeze(-3) - xy.unsqueeze(-2)) / 90
    w = off * t.exp(-0.5 * (off * off).sum(-1, keepdim=True))
    out = []
    for d in (1, 3, 6):
        both = ok[..., :-d] * ok[..., d:]
        old = v[..., :-d] * both
        new = v[..., d:] * both
        f = old @ tr(new) - tr(means) * ((old - new) @ tr(both))
        num = 0.5 * (w * (f - tr(f)).unsqueeze(-1)).sum((-3, -2))
        den = 0.5 * (w.square() * (both @ tr(both)).unsqueeze(-1)).sum((-3, -2))
        out.append(num / (1 + den.sqrt()))
    return t.stack(out, -1)


def check():
    rng = np.random.default_rng(8552)
    raw = rng.normal(80, 20, (16, 13))
    pos = rng.normal(0, 100, (16, 2))
    x = t.tensor(raw)
    xy = t.tensor(pos)
    t.testing.assert_close(common(x, xy), p.evidence(x, xy), rtol=1.0e-12, atol=1.0e-12)
    raw[rng.random(raw.shape) < 0.25] = np.nan
    x = t.tensor(raw)
    out = common(x, xy).numpy()
    for col, d in enumerate((1, 3, 6)):
        num, den = np.zeros(2), np.zeros(2)
        for i, j in zip(*np.triu_indices(16, 1)):
            use = np.isfinite(raw[i] + raw[j])
            m = use[:-d] & use[d:]
            if not m.any():
                continue
            z = raw[[i, j]]
            a, b = (z - z[:, use].mean(1, keepdims=True)) / 20
            cross = (a[:-d] * b[d:] - a[d:] * b[:-d])[m].sum()
            delta = (pos[j] - pos[i]) / 90
            w = delta * np.exp(-0.5 * delta @ delta)
            num += w * cross
            den += w * w * m.sum()
        np.testing.assert_allclose(out[:, col], num / (1 + np.sqrt(den)), atol=1.0e-12)
    t.testing.assert_close(
        common(x, xy), -common(x.flip(-1), xy), atol=1.0e-10, rtol=1.0e-10
    )


def counterexample():
    # Four sites, within-half independence and 0.8 across matched locations.
    tau = 2.0
    time = np.arange(6)
    k = np.exp(-abs(time[:, None] - time[None, :]) / tau)
    space = np.eye(4)
    space[0, 2] = space[2, 0] = space[1, 3] = space[3, 1] = 0.8
    c = np.kron(space, k)
    assert np.linalg.eigvalsh(c).min() > 0

    def numerical(n):
        z = np.zeros((8, 24))
        for j in range(4):
            start = j * 6 + 3 * (j // 2)
            for h in range(2):
                z[2 * j + h, start + h] = 1
                count = n if j % 2 == 0 else 2
                z[2 * j + h, start : start + count] -= 1 / count
        cov = z @ c @ z.T

        def fourth(a, b, d, e):
            return cov[a, b] * cov[d, e] + cov[a, d] * cov[b, e] + cov[a, e] * cov[b, d]

        return (
            fourth(0, 3, 4, 7)
            - fourth(0, 3, 5, 6)
            - fourth(1, 2, 4, 7)
            + fourth(1, 2, 5, 6)
        )

    def det(a):
        return (a[1] - a[0]) * (a[:2].mean() - a.mean())

    formula = 0.8**2 * det(np.exp(time[:3] / tau)) * det(np.exp(-time[3:] / tau))
    actual = numerical(3)
    aligned = numerical(2)
    assert actual > 1e-7 and abs(actual - formula) < 1.0e-14 and abs(aligned) < 1.0e-14
    return dict(analytic=formula, wick=actual, common=aligned)


def centered_windows(x, xy):
    def split(a):
        return t.tensor(np.stack((a[:, ::2], a[:, 1::2])), dtype=t.float64)

    pos = split(xy)
    fields = [common(v, pos).sum(-1) for v in split(x).split(13, -1)]
    return t.stack(fields).numpy()


def main():
    t.set_num_threads(1)
    check()
    example = counterexample()
    prev = pd.read_csv(HERE / "persistence/observed.csv")
    data = p.input_data()
    p.pair_evidence = centered_windows
    z, _ = p.days(*data)
    ts, q = data[0], data[4]
    block = p.Blocks(ts, q)
    month = ts.astype("datetime64[h]").astype("datetime64[M]").astype(int) % 12 + 1
    shift = p.rotate(month)
    rows = []
    for key, values in p.transforms(z):
        for window, a, b in p.pairs(values):
            match = p.bootstrap(a, b, block)
            rot = p.bootstrap(a, b[:, shift], block)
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
    df = pd.DataFrame(rows).merge(
        prev, on=["transform", "window", "metric"], suffixes=("_common", "_original")
    )
    df["difference"] = df.estimate_common - df.estimate_original
    dest = HERE / "persistence"
    df.to_csv(dest / "centering.csv", index=False, float_format="%.12g")
    write_json(
        dest / "centering.json",
        dict(
            example=example,
            sources={
                k: sha(HERE / k)
                for k in (
                    "persistence.py",
                    "pair_center.py",
                    "centering_design.json",
                    "persistence/manifest.json",
                )
            },
            table=sha(dest / "centering.csv"),
        ),
    )
    print(example)
    print(df.query("metric=='excess'").to_string(index=False))


if __name__ == "__main__":
    main()
