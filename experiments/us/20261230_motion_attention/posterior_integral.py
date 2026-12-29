"""Direction-related Bayes risks by one-dimensional integration, no sample draws."""

import argparse
from dataclasses import replace
from functools import lru_cache
import json
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.special import roots_legendre
from cubic import average_law, right
from pair_read import cases, sources
from world import VELOCITY, GAPS, LAYOUTS, layout, blocks, HERE, sha, write_json

DEST = HERE / "integral"
FILES = (
    "integral_design.json",
    "posterior_integral.py",
    "cubic.py",
    "cubic/manifest.json",
    "cubic/summary.csv",
    "cubic/limit.csv",
    "cubic/units.csv",
    "mechanism/limit.csv",
)


@lru_cache(maxsize=2)
def quadrature(n):
    x, w = roots_legendre(n)
    t, wt = [], []
    for lo, hi in ((0, 1), (1, 4), (4, 12)):
        t.extend((hi + lo) / 2 + x * (hi - lo) / 2)
        wt.extend(w * (hi - lo) / 2)
    return np.asarray(t), np.asarray(wt)


def hidden_weights(a, degree):
    """Coefficients of U, one for each eigenvector in the mean-whitened basis."""
    if not np.any(a):
        return np.ones_like(a)
    if np.max(np.abs(a)) >= 1:
        raise ValueError("both observation covariances must be positive definite")
    t, w = quadrature(degree)
    affinity = np.exp(np.log1p(-a * a).sum() / 4)
    r = 1 - 2j * t[:, None] * a
    char = np.exp(-1j * t * np.arctanh(a).sum() - 0.5 * np.log(r).sum(1))
    kernel = 2 * affinity * w / np.cosh(np.pi * t)
    return (kernel[:, None] * (char[:, None] / r).real).sum(0)


def energies(cs, bs):
    """Matrix factors for all targets. E^T C E=I and E^T delta_C E=diag(a)."""
    c, d, _ = average_law(cs, bs)
    a, e = eigh((cs[0] - cs[1]) / 2, c)
    z = (d @ e) / np.sqrt(1 - a * a)
    weights = hidden_weights(a, 96)
    check = hidden_weights(a, 56)
    err = np.max(np.abs(check - weights))
    assert err < 1e-10 and weights.min() > -1e-10 and weights.max() <= 1 + 1e-10
    return z, weights, err


def risk(g, offline=False):
    cs, bs, ts = zip(*(blocks(g, s * VELOCITY) for s in (1, -1)), strict=True)
    b, c, t = [(x[0] + x[1]) / 2 for x in [bs, cs, ts]]
    linear = t - right(b, c) @ b.T
    z, wt, err = energies(cs, bs)
    results = []
    for h in [0] if offline else [0, 6]:
        filters = {"point": np.eye(8)[2:] if offline else np.eye(8)}
        if not offline:
            filters["pair"] = np.eye(8)[::2] - np.eye(8)[1::2]
        for label, v in filters.items():
            r = np.trace(v @ linear[h::7, h::7] @ v.T) / len(v)
            norms = ((v @ z[h::7]) ** 2).mean(0)
            known = norms.sum()
            u = norms @ wt
            gain = norms @ (1 - wt)
            np.testing.assert_allclose(gain + u, known, atol=1e-10)
            assert r >= known - 1e-9 and min(u, gain) > -1e-9
            results.append(
                dict(
                    target=label,
                    h=h,
                    linear=r,
                    known=known,
                    gain=gain,
                    hidden=u,
                    bayes=r - gain,
                    weight_gap=err,
                    tail=4 * known * np.exp(-12 * np.pi) / np.pi,
                )
            )
    return results


def projection():
    rows = []
    for (k, geo, mask), g in cases(range(700, 724)):
        rows.extend(dict(template=k, layout=geo, mask=mask) | r for r in risk(g))
    data = pd.DataFrame(rows)
    cols = ["mask", "h", "target"]
    u = pd.read_csv(HERE / "cubic/units.csv")
    joined = u.merge(data, on=cols + ["template", "layout"], validate="many_to_one")
    assert len(joined) == len(u) == 3456
    np.testing.assert_allclose(joined.known_x, joined.known_y, atol=1e-8)
    assert (joined["free"] <= joined.gain + 1e-9).all()
    assert (joined.shifted <= joined["free"] + 1e-9).all()
    summary = data.groupby(cols, as_index=False)[
        ["linear", "known", "gain", "hidden", "bayes"]
    ].mean()
    return data, summary


def aperture():
    frame = pd.read_csv(HERE / "cubic/limit.csv")
    data = []
    for row in frame.itertuples():
        g = layout(row.template, "open", row.mask, width=row.width)
        a = risk(g, True)[0]
        np.testing.assert_allclose(a["known"], row.known, atol=1e-9)
        assert row.shifted <= row.free + 1e-9 and a["gain"] >= row.free - 1e-9
        data.append(
            a
            | dict(
                width=row.width,
                template=row.template,
                mask=row.mask,
                free=row.free,
                shifted=row.shifted,
                remaining=a["gain"] - row.free,
            )
        )
    frame = pd.DataFrame(data)
    result = frame.groupby("width", as_index=False)[
        ["known", "gain", "hidden", "free", "shifted", "remaining"]
    ].mean()
    prev = pd.read_csv(HERE / "mechanism/limit.csv")
    result = result.merge(
        prev[["width", "observable", "wick"]], on="width", validate="one_to_one"
    )
    return frame, result


def innovation():
    rows = []
    for k in range(200, 224):
        for geo in LAYOUTS:
            a, b = [layout(k, geo, gap) for gap in GAPS]
            c = replace(a, mask=a.mask & b.mask)
            assert (a.mask.sum(), b.mask.sum(), c.mask.sum()) == (132, 132, 100)
            base = risk(c)
            for mask, g in zip(GAPS, (a, b), strict=True):
                for r, q in zip(risk(g), base, strict=True):
                    assert r["h"] == q["h"] and r["target"] == q["target"]
                    diff = q["bayes"] - r["bayes"]
                    assert diff >= -1e-9
                    rows.append(
                        r
                        | dict(
                            template=k,
                            layout=geo,
                            mask=mask,
                            shared=q["bayes"],
                            information=diff,
                        )
                    )
    data = pd.DataFrame(rows)
    cols = ["mask", "h", "target"]
    summary = data.groupby(cols, as_index=False)[
        ["linear", "known", "gain", "hidden", "bayes", "shared", "information"]
    ].mean()
    a, b = [summary[summary["mask"] == gap] for gap in GAPS]
    np.testing.assert_allclose(a.shared, b.shared, atol=1e-10)
    return data, summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    check = p.parse_args().verify
    src = sources(*FILES)
    path = DEST / "manifest.json"
    if check or path.exists():
        meta = json.loads(path.read_bytes())
        assert src == meta["sources"]
        assert all(sha(DEST / k) == v for k, v in meta["tables"].items())
        check = True
    hashes = {}
    gaps = []
    tails = []
    for fn in (aperture, projection, innovation):
        units, summary = fn()
        gaps.append(float(units.weight_gap.max()))
        tails.append(float(units["tail"].max()))
        for suffix, t in (("_units", units), ("", summary)):
            f = DEST / (fn.__name__ + suffix + ".csv")
            if check:
                pd.testing.assert_frame_equal(
                    pd.read_csv(f),
                    t,
                    check_dtype=False,
                    check_exact=False,
                    rtol=1e-8,
                    atol=1e-9,
                )
            else:
                DEST.mkdir(exist_ok=True)
                t.to_csv(f, index=False, float_format="%.15g", lineterminator="\n")
            hashes[f.name] = sha(f)
        show = summary if fn == aperture else summary.query("target=='point' and h==0")
        print(fn.__name__, len(units))
        print(show.to_string(index=False))
    if not check:
        write_json(
            path,
            dict(
                sources=src,
                tables=hashes,
                max_order_discrepancy=max(gaps),
                tail_bound=max(tails),
                scope="Posterior energy from known covariances only. Independent of fitted models.",
            ),
        )
    print("Max weight discrepancy and tail bound", max(gaps), max(tails))


if __name__ == "__main__":
    main()
