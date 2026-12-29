"""Known-law population projection for one unsaturated quadratic attention gate."""

import argparse
import json
import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.special import softmax
from world import HERE, GAPS, VELOCITY, blocks, layout, sha, write_json
from pair_read import cases, matrices, sources, WIDTHS

DEST = HERE / "cubic"
FILES = ("cubic.py", "cubic_design.json", "mechanism/limit.csv")


def right(b, c):
    return solve(c, b.T, assume_a="pos").T


def inner(a, b):
    return np.sum(a * b) / len(a)


def average_law(cs, bs):
    """Linear predictor, residual cross-covariance at sign + and gain G+U."""
    c = (cs[0] + cs[1]) / 2
    lin = right((bs[0] + bs[1]) / 2, c)
    residual = bs[0] - lin @ cs[0]
    known = sum(inner(right(residual, s), residual) for s in cs) / 2
    return c, residual, known


def moments(c, w):
    """Raw E[Q yy^T] and E[Q^2 yy^T] under N(0,c); Q=y^T w y."""
    wc = w @ c
    t = np.trace(wc)
    cwc = c @ wc
    return (
        t * c + 2 * cwc,
        (t**2 + 2 * np.sum(wc * wc.T)) * c + 4 * t * cwc + 8 * (cwc @ wc),
    )


def interaction(cs, residual, w):
    """Cross-moment J and residualized-feature covariance N in the mixture."""
    c = (cs[0] + cs[1]) / 2
    delta = (cs[0] - cs[1]) / 2
    j = np.trace(w @ delta) * residual + 2 * (residual @ w @ delta)
    p, u = [0.5 * (a + b) for a, b in zip(*(moments(s, w) for s in cs), strict=True)]
    n = u - right(p, c) @ p.T
    return j, (n + n.T) / 2


def improvement(j, n, v):
    """Use all linear value matrices or a scalar times the preassigned one."""
    if not n.any():
        assert not j.any()
        return 0.0, 0.0
    free = inner(right(j, n), j)
    d = inner(v @ n, v)
    fixed = inner(j, v) ** 2 / d if d > 0 else 0.0
    assert -1e-10 <= fixed <= free + 1e-10
    return free, fixed


def rectangle(g):
    """Sum of all three complete-rectangle matrices in observation order."""
    station, time = np.where(g.mask)
    same = station[:, None] == station
    p = np.eye(len(time)) - same / same.sum(1, keepdims=True)
    xy = g.xy[station]
    dx = (xy[None, :, :] - xy[:, None, :]) / 90
    w = dx[..., 0] * np.exp(-0.5 * (dx**2).sum(2))
    u = np.zeros_like(w)
    for lag in WIDTHS:
        valid = time[None, :] - time[:, None] == lag
        valid &= g.mask[station[:, None], time[None, :]]
        valid &= g.mask[station[None, :], time[:, None]]
        a = w * valid
        u += (a + a.T) / (2 * (1 + np.sqrt(0.5 * (a**2).sum())))
    out = p @ u @ p / 400
    if np.max(np.abs(out)) < 1e-15:
        return np.zeros_like(out)
    return out


def shifted(g, h):
    """Half difference of the two scalar softmax rows, weights in raw mm."""
    pos, _ = g.locations()
    xy = pos[None, :, :2] - g.q[:, None, :]
    dt = h - pos[:, 2, None]

    def read(s):
        offset = xy + s * dt * VELOCITY
        return softmax(-0.5 * ((offset / 45) ** 2).sum(-1) + pos[:, 2] / 4, axis=1)

    return (read(1) - read(-1)) / 2


def precision(cs):
    eye = np.eye(len(cs[0]))
    return (right(eye, cs[1]) - right(eye, cs[0])) / 2


def law(g):
    c, b = zip(*(blocks(g, s * VELOCITY)[:2] for s in (1, -1)), strict=True)
    return c, b


def quantify(g):
    cs, bs = law(g)
    c, residual, _ = average_law(cs, bs)
    for statistic, w in [
        ("rectangle", rectangle(g)),
        ("pair", matrices(g).sum(0)),
        ("precision", precision(cs)),
    ]:
        j, n = interaction(cs, residual, w)
        sep = np.trace(w @ (cs[0] - cs[1])) / 2
        # In a matched Gaussian law the regression residual is independent of Y.
        j0, _ = interaction((c, c), np.zeros_like(residual), w)
        assert not j0.any()
        for h in [0, 6]:
            v = shifted(g, h)
            for label, transform in [
                ("point", np.eye(8)),
                ("pair", np.eye(8)[::2] - np.eye(8)[1::2]),
            ]:
                a = transform @ residual[h::7]
                free, fixed = improvement(transform @ j[h::7], n, transform @ v)
                known = sum(inner(right(a, s), a) for s in cs) / 2
                assert free <= known + 1e-9
                yield dict(
                    statistic=statistic,
                    h=h,
                    target=label,
                    known=known,
                    free=free,
                    shifted=fixed,
                    separation=sep,
                )


def small_width():
    limit = pd.read_csv(HERE / "mechanism/limit.csv")
    rows = []
    for width in limit.width:
        for k in range(200, 208):
            for gap in GAPS:
                g = layout(k, "open", gap, width=width)
                cs, bs = law(g)
                _, residual, known = average_law(cs, [b[14::7] for b in bs])
                j, n = interaction(cs, residual, precision(cs))
                free, fixed = improvement(j, n, shifted(g, 0)[2:])
                rows.append(
                    dict(
                        width=width,
                        template=k,
                        mask=gap,
                        known=known,
                        free=free,
                        shifted=fixed,
                    )
                )
    frame = pd.DataFrame(rows)
    means = frame.groupby("width").mean(numeric_only=True)
    np.testing.assert_allclose(means.known, limit.known_gain, atol=1e-8)
    return frame


def results():
    units = pd.DataFrame(
        [
            dict(template=k, layout=geo, mask=mask) | item
            for (k, geo, mask), g in cases(range(700, 724))
            for item in quantify(g)
        ]
    )
    assert len(units) == 3456
    for gap in GAPS:
        for row in quantify(layout(700, "line", gap)):
            assert abs(row["free"]) < 1e-20
    keys = ["mask", "statistic", "h", "target"]
    summary = units.groupby(keys, as_index=False)[
        ["known", "free", "shifted", "separation"]
    ].mean()
    summary["free_of_known"] = summary.free / summary.known
    summary["shifted_of_known"] = summary.shifted / summary.known
    limits = small_width()
    return dict(units=units, summary=summary, limit=limits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    check = parser.parse_args().verify
    src = sources(*FILES)
    path = DEST / "manifest.json"
    if check or path.exists():
        meta = json.loads(path.read_bytes())
        assert src == meta["sources"]
        assert all(sha(DEST / k) == v for k, v in meta["tables"].items())
        check = True
    data = results()
    hashes = {}
    for name, frame in data.items():
        file = DEST / (name + ".csv")
        if check:
            pd.testing.assert_frame_equal(
                pd.read_csv(file),
                frame,
                check_dtype=False,
                check_exact=False,
                rtol=1e-8,
                atol=1e-9,
            )
        else:
            DEST.mkdir(exist_ok=True)
            frame.to_csv(file, index=False, float_format="%.15g", lineterminator="\n")
        hashes[file.name] = sha(file)
    if not check:
        write_json(
            path,
            dict(
                sources=src,
                tables=hashes,
                scope="Analytical projection in a cubic class. No trained model, predictor changes or real data. Denominator is G+U.",
            ),
        )
    print(
        data["summary"]
        .query("target=='point' and h==0")
        .round(5)
        .to_string(index=False)
    )
    print(data["limit"].groupby("width")[["known", "free", "shifted"]].mean())
    print("Recomputed population projections:", len(data["units"]))


if __name__ == "__main__":
    main()
