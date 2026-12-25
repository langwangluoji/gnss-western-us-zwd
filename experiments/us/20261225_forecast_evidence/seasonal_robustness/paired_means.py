"""Fixed calendar substitutions on common days, then station roots and paired year changes."""

import numpy as np

CAL = ("H", "S", "T", "M")
BANDS = (30, 90)
COLUMNS = (
    *CAL,
    *("week_" + k for k in CAL),
    *("firstH_" + k for k in CAL if k != "H"),
    "original",
)
COMPARISON = (
    [(a, b, "early", k) for k in CAL for a, b in [(k, "week_" + k)]]
    + [(k, "original", "unaltered", k) for k in CAL]
    + [("firstH_" + k, "week_" + k, "firstH", k) for k in CAL if k != "H"]
)
FIELDS = ("rmse", "bias", "mae", "mse")
SCORES = ("observed_mse", "season_mse", "combined_mse", "correction_mse", "pairing")


def totals(values, good):
    """Each row contains a matched average. The early numerator uses the full denominator."""
    assert set(values) == {"obs", "original", *CAL}
    assert good.ndim == 3 and good.shape[-1] == 90
    assert all(v.shape == good.shape for v in values.values())
    week = good[..., :7]
    for length in BANDS:
        take = good[..., :length]
        n = take.sum(2)
        den = np.maximum(1, n)

        def point(a):
            return np.sum(a[..., :length], where=take, axis=2, dtype=float) / den

        def first(a):
            return np.sum(a[..., :7], where=week, axis=2, dtype=float) / den

        means = {k: point(x) for k, x in values.items()}
        target = means.pop("obs")
        s = first(values["original"])
        h = first(values["H"])
        for k in CAL:
            b = first(values[k])
            means["week_" + k] = means[k] + (s - b)
            if k != "H":
                means["firstH_" + k] = means[k] + (h - b)
        pr = np.stack([means[c] for c in COLUMNS], -1)
        assert np.isfinite(pr).all() and np.isfinite(target).all()
        yield length, n, target, pr


def mask(n, length, all_days=False):
    keep = n == length if all_days else n * 5 >= length * 4
    return keep & (keep.sum(0) >= 30)[None, :]


def mean(x, valid, root=False):
    counts = valid.sum(0)
    ok = counts > 0
    if not ok.any():
        return np.full(x.shape[2:], np.nan)
    q = np.sum(x, where=valid[..., None], axis=0, dtype=float)[ok] / counts[ok, None]
    return np.mean(np.sqrt(q) if root else q, axis=0)


def annual(values, nobs):
    out = []
    squares = []
    masks = []
    good = np.isfinite(values["obs"]) & (nobs >= 180)[None, :, None]
    for length, n, y, p in totals(values, good):
        e = p - y[..., None]
        loss = e**2
        for support in ("standard", "complete"):
            valid = mask(n, length, support == "complete")
            score = [
                mean(loss, valid, True),
                mean(e, valid),
                mean(abs(e), valid),
                mean(loss, valid),
            ]
            for j, k in enumerate(COLUMNS):
                out.append(
                    dict(
                        model=k,
                        endpoint="D1-" + str(length),
                        support=support,
                        sites=int(valid.any(0).sum()),
                        records=int(valid.sum()),
                        **{key: metric[j] for key, metric in zip(FIELDS, score)},
                    )
                )
            if support == "standard":
                masks.append(valid)
                squares.append(loss)
    return out, np.stack(masks, 2), np.stack(squares, 2)


def relative_changes(a, b, i, j):
    """Forecast changes use the same pair mask as the observations and may be negative."""
    diffs = {
        k: np.subtract(a["values"][k][i], b["values"][k][j], dtype=float) / np.sqrt(2.0)
        for k in ("obs", "original", *CAL)
    }
    good = (
        np.isfinite(diffs["obs"])
        & ((a["nobs"] >= 180) & (b["nobs"] >= 180))[None, :, None]
    )
    out = []
    for length, n, y, p in totals(diffs, good):
        v = mask(n, length)
        for k in CAL:
            c = p[..., COLUMNS.index(k)]
            f = p[..., COLUMNS.index("week_" + k)]
            a0 = f - c
            scores = np.stack(
                [y * y, (y - c) ** 2, (y - f) ** 2, (y - a0) ** 2, -2 * c * a0], -1
            )
            result = dict(zip(SCORES, mean(scores, v)))
            if v.any():
                if (
                    abs(
                        result["combined_mse"]
                        - (
                            result["season_mse"]
                            + result["correction_mse"]
                            - result["observed_mse"]
                            - result["pairing"]
                        )
                    )
                    > 5.0e-8
                ):
                    raise ArithmeticError("Paired mean accounting failed.")
            out.append(
                dict(
                    background=k,
                    endpoint="D1-" + str(length),
                    sites=int(v.any(0).sum()),
                    records=int(v.sum()),
                    **result,
                )
            )
    return out


def difference(x):
    """Last dimension represents the 12 paired predictions."""
    return np.stack(
        [
            x[..., COLUMNS.index(a)] - x[..., COLUMNS.index(b)]
            for a, b, _, _ in COMPARISON
        ],
        axis=-1,
    )


def array(t):
    ep = ["D1-" + str(length) for length in BANDS]
    d = (
        t[t.support == "standard"]
        .pivot(index="endpoint", columns="model", values="rmse")
        .reindex(index=ep, columns=COLUMNS)
    )
    assert np.isfinite(d.to_numpy()).all()
    return d.to_numpy()
