"""Apply observation cutoffs to stored early corrections. No target data enter paths."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
Y = HERE.parents[1] / "20261225_matched_networks"
sys.path.insert(0, str(Y / "anomalies"))
from difference import matched, monthdays

OFFSET = 12
AGES = (*range(8), 12)
LEADS = {"D1": 1, "D1-7": 7, "D1-30": 30, "D1-90": 90}
RULES = ("short", "week_west")
SUPPORT = ("standard", "complete")


def starting_curve(x):
    s = x["season"]
    assert s.shape[-1] == 90 and np.array_equal(s[1:, :, :-1], s[:-1, :, 1:])
    assert np.all(np.isfinite(s)) and np.all(s >= 0)
    for k in RULES:
        assert np.array_equal(x[k][..., 7:], s[..., 7:])
    return s[OFFSET:].astype(float)


def responses(x, k):
    """Every returned value is a correction in mm, zero after the first week."""
    v = x[k]
    s = x["season"]
    n, m, _ = s.shape
    assert n > OFFSET and s.shape == v.shape
    assert v.min() >= 0 and np.isfinite(v).all()
    out = np.zeros((n - OFFSET, m, 7, len(AGES)), float)
    for i, d in enumerate(AGES):
        if d:
            assert np.array_equal(s[OFFSET:, :, : 90 - d], s[OFFSET - d : n - d, :, d:])
        if d >= 7:
            continue
        u = v[OFFSET - d : n - d, :, d:7]
        t = out[:, :, : 7 - d, i]
        t[:] = u.astype(float) - s[OFFSET:, :, : 7 - d]
        assert np.array_equal(t + s[OFFSET:, :, : 7 - d], u)
    return out


def observed(obs, days):
    z = obs[OFFSET:]
    assert z.ndim == 3 and z.shape[2] == 90
    good = np.isfinite(z) & (days >= 180)[None, :, None]
    return np.where(good, z, 0.0).astype(float), good


def collapse(z, ok, deltas):
    # Responses have seven lead slots but share the denominator of the full window.
    assert (
        z.shape == ok.shape and z.shape[:2] == deltas.shape[:2] and deltas.shape[2] == 7
    )
    n = np.stack([np.sum(ok[:, :, :h], 2) for h in LEADS.values()], -1)
    den = np.maximum(n, 1)
    truth = (
        np.stack(
            [
                np.sum(z[:, :, :h], 2, where=ok[:, :, :h], dtype=float)
                for h in LEADS.values()
            ],
            -1,
        )
        / den
    )
    head = np.where(ok[..., :7, None], deltas, 0.0)
    seven = head.sum(2, dtype=float)
    a = (
        np.stack([head[:, :, 0] if h == 1 else seven for h in LEADS.values()], 2)
        / den[..., None]
    )
    assert np.isfinite(a).all() and np.isfinite(truth).all()
    return truth, a, n


def retained(n, support):
    widths = np.array(list(LEADS.values()))
    mask = (5 * n >= 4 * widths) if support == "standard" else (n == widths)
    return mask & (mask.sum(0) >= 30)[None]


def metrics(z, a, n, labels, targets=False):
    err = a - z[..., None]
    assert len(labels) == a.shape[-1]
    rows = []
    for support in SUPPORT:
        use = retained(n, support)
        count = use.sum(0)
        total = count.sum(0)
        valid = count > 0
        sites = valid.sum(0)
        weights = np.where(valid, 1 / np.maximum(1, count), 0.0)

        def mean(v, root=False):
            grid = np.sum(v, 0, where=use[..., None], dtype=float) * weights[..., None]
            if root:
                grid = np.sqrt(grid)
            num = grid.sum(0)
            return np.divide(
                num,
                sites[:, None],
                out=np.full_like(num, np.nan),
                where=sites[:, None] > 0,
            )

        stats = dict(
            rmse=mean(err**2, True),
            mse=mean(err**2),
            mae=mean(abs(err)),
            bias=mean(err),
        )
        if targets:
            # For changes the unmodified observation contrast is also retained.
            stats.update(target_sq=mean((z[..., None] ** 2) * np.ones(len(labels))))
        for j, k in enumerate(LEADS):
            for i, label in enumerate(labels):
                rows.append(
                    dict(
                        support=support,
                        endpoint=k,
                        sites=int(sites[j]),
                        records=int(total[j]),
                        delay=label,
                        **{m: r[j, i] for m, r in stats.items()},
                    )
                )
    return pd.DataFrame(rows)


def paired(left, right, rule):
    i, j = matched(left["year"], right["year"])
    use = (i >= OFFSET) & (j >= OFFSET)
    i, j = i[use] - OFFSET, j[use] - OFFSET
    assert np.array_equal(left["names"], right["names"])
    ok = left["valid"][i] & right["valid"][j]
    y = (left["y"][i] - right["y"][j]) / np.sqrt(2)
    a = (left[rule][i] - right[rule][j]) / np.sqrt(2)
    t = metrics(*collapse(y, ok, a), AGES, targets=True)
    equal = t[t.delay == 12]
    np.testing.assert_allclose(
        equal.mse, equal.target_sq, rtol=0, atol=1e-9, equal_nan=True
    )
    return t.assign(a=left["year"], b=right["year"], model=rule)


def donor_dates(y):
    now = monthdays(y)[OFFSET:, :8]
    prev = monthdays(y - 1)[OFFSET:, :8]
    prevmap = {tuple(id): i for i, id in enumerate(prev)}
    row = np.asarray([i for i, k in enumerate(now) if tuple(k) in prevmap])
    donor = np.asarray([prevmap[tuple(now[i])] for i in row])
    assert np.array_equal(now[row], prev[donor])
    return row, donor


def donor(prev, cur, s, rule):
    assert prev["year"] + 1 == cur["year"] and np.array_equal(
        prev["names"], cur["names"]
    )
    row, idx = donor_dates(cur["year"])
    base = s[row]
    old = prev[rule][idx, :, :, 0]
    orig = cur[rule][row, :, :, 0]
    raw = base[:, :, :7] + old
    prior = np.maximum(0, raw) - base[:, :, :7]
    paths = np.stack([np.zeros_like(orig), orig, prior], -1)
    terms = collapse(cur["y"][row] - base, cur["valid"][row], paths)
    scores = metrics(*terms, ("season", "fresh", "earlier"))
    return scores.assign(model=rule, year=cur["year"]), dict(
        starts=len(row),
        early_days=raw.size,
        negative=int((raw < 0).sum()),
        model=rule,
        year=cur["year"],
    )
