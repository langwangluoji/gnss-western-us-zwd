"""Within-month contrasts by distance and height on the paired 2019 panel."""

from paired import HERE, PLAN, panel, table, get
import argparse
import numpy as np
import pandas as pd

S = PLAN["scale"]


def moments(y, m, i, j):
    """Sums per pair, averaged over member losses, on common dates.

    m has dimensions [seed,layout,issue,site]. Each ensemble prediction
    averages the two fitted seeds for the same layout.
    """
    dx = y[:, i] - y[:, j]
    ok = np.isfinite(dx)
    n = ok.sum(0)
    keep = n >= S["minimum_common_per_month"]
    x = np.where(ok, dx, 0.0)
    z = m[..., i] - m[..., j]
    assert (np.isfinite(z) == ok).all()
    z = np.where(ok, z, 0.0)
    a = z.mean(0)
    out = []
    for _ in range(2):
        yy = (x * x).sum(0)
        mm = (z * z).sum(2).mean((0, 1))
        ym = (x * z).sum(2).mean((0, 1))
        aa = (a * a).sum(1).mean(0)
        loss = np.square(x - z).sum(2).mean((0, 1))
        np.testing.assert_allclose(loss, yy + mm - 2 * ym, rtol=1e-8, atol=1e-7)
        assert np.all(aa <= mm + 1e-7)
        out.append(np.where(keep[:, None], np.stack([n, yy, mm, ym, aa], axis=1), 0.0))
        x -= ok * (x.sum(0) / np.maximum(n, 1))
        z -= ok * (z.sum(2, keepdims=True) / np.maximum(n, 1))
        a = z.mean(0)
    return np.stack(out)


def calendar(ts, h):
    months = (ts + h).astype("datetime64[h]").astype("datetime64[M]")
    _, group = np.unique(months, return_inverse=True)
    assert len(np.unique(months)) == 12
    gap = np.abs(ts[:, None] - ts[None])
    near = np.zeros((12, 12), dtype=bool)
    a, b = np.where(gap <= 342)
    near[group[a], group[b]] = True
    assert np.all(np.diag(near))
    early = np.arange(12) < 6
    forward = early & ~near[:, ~early].any(1)
    assert forward.any() and np.all(
        gap[np.isin(group, np.where(forward)[0])][:, group >= 6] > 342
    )
    return group, (~near).astype(float), forward.astype(float)


def score_folds(data, train, test):
    """Allow case deletion (axis 0), sum errors across scored months.

    Training weights are defined once from the dates of the original schedule.
    The fit is recomputed for each deletion on the months that remain.
    """
    fit = np.einsum("fm,bmk->bfk", train, data)
    val = np.einsum("fm,bmk->bfk", test, data)
    if np.any(fit[..., 2] < 1e-10) or np.any(val[..., 0].sum(1) < 1):
        return None
    n, yy, mm, ym, _ = val.transpose(2, 0, 1)
    ls = fit[..., 3] / fit[..., 2]
    restore = np.sqrt(fit[..., 1] / fit[..., 2])

    def rmse(scale):
        sse = yy - 2 * ym * scale + mm * scale**2
        assert np.all(sse >= -1e-6)
        return np.sqrt(np.maximum(sse, 0).sum(1) / n.sum(1))

    base = rmse(1.0)
    return base, {"slope": base - rmse(ls), "restore": base - rmse(restore)}


def describe(sums):
    n, yy, mm, ym, aa = sums
    assert n > 0 and yy > 0 and mm > 0
    unit = np.sqrt((yy - 2 * ym + mm) / n)
    best = np.sqrt(max(0.0, (yy - ym**2 / mm) / n))
    np.testing.assert_allclose(unit**2 - best**2, (ym - mm) ** 2 / (n * mm), atol=1e-7)
    return dict(
        records=int(n),
        obs_gamma=yy / (2 * n),
        mean_gamma=mm / (2 * n),
        semivariance_ratio=mm / yy,
        pred_resid_product=(ym - mm) / n,
        slope=ym / mm,
        restore=np.sqrt(yy / mm),
        rmse=unit,
        oracle_scalar_gain=unit - best,
        ensemble_rmse=np.sqrt((yy - 2 * ym + aa) / n),
        skill=1 - unit**2 * n / yy,
    )


def sensitivity(z, u, v, train, forward, meta):
    """Each omitted square removes all pairs with either endpoint there."""
    occupied = np.unique(np.r_[u, v])
    full = z.sum(axis=1)
    drop = np.array([z[:, (u != g) & (v != g)].sum(axis=1) for g in occupied])
    data = np.concatenate([full[None], (1 - np.eye(12))[..., None] * full, drop])
    cv = score_folds(data, train, np.eye(12))
    fw = score_folds(data, forward[None], (np.arange(12) >= 6)[None])
    if cv is None or fw is None:
        return []
    rows = []
    for rule, gains in cv[1].items():
        other = fw[1][rule]
        ok = meta["pairs"] >= 10 and meta["squares"] >= 8
        entry = dict(
            **meta,
            rule=rule,
            cv_base=cv[0][0],
            cv_gain=gains[0],
            fw_base=fw[0][0],
            fw_gain=other[0],
            supported=ok,
            passes=bool(ok and min(gains.min(), other.min()) > 0),
        )
        for fold, delta in (("cv", gains), ("fw", other)):
            for unit, subset in (("month", delta[1:13]), ("square", delta[13:])):
                entry[f"{fold}_min_{unit}"] = subset.min()
                entry[f"{fold}_max_{unit}"] = subset.max()
        rows.append(entry)
    return rows


def scales(ts, q, y, forecasts, h):
    i, j = np.triu_indices(len(q), 1)
    distance = np.linalg.norm(q[i, :2] - q[j, :2], axis=1) * 1000
    height = abs(q[i, 2] - q[j, 2]) * 3000
    _, squares = np.unique(np.floor(q[:, :2] * 5), axis=0, return_inverse=True)
    group, train, forward = calendar(ts, h)
    z = np.stack(
        [moments(y[group == m], forecasts[:, :, group == m], i, j) for m in range(12)],
        axis=1,
    )
    assert z.shape == (2, 12, len(i), 5)
    np.testing.assert_array_equal(z[0, ..., 0], z[1, ..., 0])
    assert np.all(z[0, ..., 1:3] >= z[1, ..., 1:3] - 1e-6)
    use = z[0, ..., 0].sum(0) > 0
    edges = S["edges_km"]
    ranges = [*zip(edges, edges[1:]), (25, 150)]
    high = height >= S["height_split_m"]
    result, tests = [], []
    for lo, hi in ranges:
        for key, subgroup in [("all", True), ("low", ~high), ("high", high)]:
            sel = use & (distance > lo) & (distance <= hi) & subgroup
            if not sel.any():
                continue
            a, b = squares[i[sel]], squares[j[sel]]
            meta = dict(
                h=h,
                lo=lo,
                hi=hi,
                height=key,
                pairs=int(sel.sum()),
                squares=len(np.unique(np.r_[a, b])),
            )
            for values, name in zip(z, ("raw", "centred"), strict=True):
                info = dict(**meta, scale=name)
                sums = describe(values[:, sel].sum((0, 1)))
                result.append(dict(**info, **sums))
                rows = sensitivity(values[:, sel], a, b, train, forward, info)
                for row in rows:
                    np.testing.assert_allclose(row["cv_base"], sums["rmse"], atol=1e-8)
                    # The forward fit uses a single multiplier. The month folds
                    # have distinct multipliers and do not share this bound.
                    late = describe(values[6:, sel].sum((0, 1)))
                    assert row["fw_gain"] <= late["oracle_scalar_gain"] + 1e-8
                tests.extend(rows)
    return pd.DataFrame(result), pd.DataFrame(tests)


def main(write):
    ts, q, y, labels, keep, valid, density = panel()
    err = np.stack(
        [
            get(S["model"], seed, ts, labels)[0][density == S["references"]]
            for seed in PLAN["seeds"]
        ]
    )
    obs = np.where(valid[..., None], y[:, keep], np.nan).astype(float)
    estimate = obs + err[:, :, :, keep, :]
    summary, tests = zip(
        *(scales(ts, q, obs[..., h], estimate[..., h], h) for h in S["leads"])
    )
    values = pd.concat(summary, ignore_index=True)
    held = pd.concat(tests, ignore_index=True)
    print(
        values.query("scale=='centred' and height=='all'")
        .round(4)
        .to_string(index=False)
    )
    print(
        held.query("scale=='centred' and height=='all'").round(4).to_string(index=False)
    )
    if write:
        table(HERE / "increments.csv", values)
        table(HERE / "transport.csv", held)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    main(p.parse_args().write)
