"""Check published scores from day-indexed matrices, without the scoring classes."""

import numpy as np
import pandas as pd
from pathlib import Path
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from center_frame import (
    U,
    Z,
    PERIOD,
    FULL,
    REGIONS,
    STORE,
    SEALED,
    SCORES,
    TARGETS,
    read,
    write,
    table,
    digest,
    load,
    query,
)
from center_lock import released

sys.path.insert(0, str(Z / "associations"))
from orthogonal import residuals, covariance_components

KEY = ["series", "region", "year", "support", "model", "endpoint"]
SCORE = ["rmse", "bias", "mae", "pooled_rmse", "target", "mse"]
GROUP = ["region", "year", "model", "endpoint"]


def endpoints():
    for a, b in [
        (1, 1),
        (1, 7),
        (2, 7),
        (8, 14),
        (15, 30),
        (30, 30),
        (90, 90),
        (1, 30),
        (1, 90),
        (8, 90),
        (8, 30),
        (31, 60),
        (61, 90),
        (31, 90),
    ]:
        yield "band", f"D{a}" if a == b else f"D{a}-{b}", a, b
    for a in range(1, 91, 7):
        yield "weeks", f"W{1+a//7}", a, min(a + 6, 90)
    for k in range(1, 91):
        yield "days", f"D{k}", k, k


def annual(job):
    released()
    r, y = job
    path = STORE / "outcomes" / f"{r}_{y}.npz"
    doc = load(TARGETS)
    assert digest(path) == doc["files"][path.name]["hash"]
    months = pd.date_range(
        f"{y}-01-01", f"{y}-11-30" if y == 2026 else f"{y}-12-31"
    ).month.to_numpy()
    with np.load(path) as archive:
        original = archive["z"].astype(float)
        assert np.array_equal(archive["stations"], query(r).station)
    assert len(months) == len(original)
    eligible = np.isfinite(original).sum(0) >= 180
    i = np.arange(len(original) - 90)[:, None] + np.arange(1, 91)[None, :]
    obs = original[i].transpose(0, 2, 1)
    folder = STORE / "forecasts" / (r + "_" + str(y))
    ledger = read(U / "forecast_files.csv")
    matrices = {}
    for x in ledger[(ledger.region == r) & (ledger.year == y)].itertuples():
        f = folder / x.name
        assert digest(f) == x.sha256
        if f.suffix == ".npy":
            matrices[f.stem] = np.load(f, mmap_mode="r")
    assert len(matrices) == 14
    tables = []
    terms = []
    for series, tag, i, j in endpoints():
        valid = np.isfinite(obs[..., i - 1 : j])
        n = valid.sum(2)
        den = n.clip(min=1)
        actual = np.nansum(obs[..., i - 1 : j], 2) / den
        for support in (
            ("standard", "complete") if series != "days" else ("standard",)
        ):
            take = (
                (n * 5 >= 4 * (j - i + 1))
                if support == "standard"
                else (n == j - i + 1)
            )
            use = eligible & (take.sum(0) >= 30)
            selected = take & use
            cnt = selected.sum(0)
            total = int(cnt.sum())

            def per(x):
                return np.sum(np.where(selected, x, 0), 0)[use] / cnt[use]

            for k, p in matrices.items():
                row = dict(
                    region=r,
                    year=y,
                    model=k,
                    series=series,
                    endpoint=tag,
                    support=support,
                    sites=int(use.sum()),
                    records=total,
                )
                if total > 0:
                    diff = (
                        np.where(
                            valid,
                            p[..., i - 1 : j].astype(float) - obs[..., i - 1 : j],
                            0,
                        ).sum(2)
                        / den
                    )
                    mse = per(diff**2)
                    row.update(
                        rmse=np.sqrt(mse).mean(),
                        bias=per(diff).mean(),
                        mae=per(abs(diff)).mean(),
                        mse=mse.mean(),
                        pooled_rmse=np.sqrt((mse * cnt[use]).sum() / total),
                        target=per(actual).mean(),
                    )
                    if (
                        series == "band"
                        and i == 1
                        and j in (30, 90)
                        and k in ("L", "center_L", "blend")
                    ):
                        values = residuals(obs, matrices["S"], p, j)
                        a = covariance_components(values, selected, months[:-90])
                        assert abs(row["rmse"] - a["full"]) < 1.0e-9
                        terms.append(
                            dict(
                                region=r,
                                year=y,
                                support=support,
                                model=k,
                                endpoint=tag,
                                **a,
                            )
                        )
                tables.append(row)
    print("verified", r, y, len(tables), flush=True)
    return pd.DataFrame(tables), pd.DataFrame(terms)


def check_joint(annual, ci):
    q = annual[(annual.support == "standard") & (annual.series == "band")]
    s = q.set_index(GROUP)
    t = ci[
        (ci.region == "mean")
        & (ci.period == "2019-25")
        & (ci["mode"] == "combined")
        & (ci.span == 90)
    ]
    counts = 0
    flips = np.array(list(product([-1.0, 1.0], repeat=7)))
    for fam, k in t.groupby("family"):
        gain = []
        for r in k.itertuples():
            out = np.array(
                [
                    [
                        s.loc[(a, y, r.baseline, r.endpoint), "rmse"]
                        - s.loc[(a, y, r.model, r.endpoint), "rmse"]
                        for y in FULL
                    ]
                    for a in REGIONS
                ]
            )
            assert abs(out.mean() - r.gain) < 1.0e-8
            assert (out.mean(0) > 1.0e-8).sum() == r.positive
            assert (out.mean(1) > 1.0e-8).sum() == r.positive_regions
            gain.append(out.mean(0))
            counts += 1
        g = np.stack(gain)
        norms = (g**2).sum(1) ** 0.5
        statistic = abs((g @ flips.T) / norms[:, None].clip(min=1e-15))
        observed = statistic[:, -1]
        # Reconstruct the 128 common sign assignments using independent arithmetic.
        p = (statistic >= observed[:, None] - 1.0e-10).mean(1)
        test = (statistic.max(0) >= observed[:, None] - 1.0e-10).mean(1)
        np.testing.assert_allclose(p, k.flip, atol=1.0e-10, rtol=0.0)
        np.testing.assert_allclose(test, k.flip_adjusted, atol=1.0e-10, rtol=0.0)
    return counts


def run():
    revision = released()
    m = load(SCORES / "receipt.json")
    for k, v in m["tables"].items():
        assert digest(SCORES / (k + ".csv")) == v
    with ProcessPoolExecutor(3) as pool:
        data, terms = zip(*pool.map(annual, [(r, y) for y in PERIOD for r in REGIONS]))
    t = pd.concat(data, ignore_index=True)
    rows = pd.concat(
        [pd.read_csv(SCORES / (v + ".csv")) for v in ("annual", "daily", "weekly")]
    )
    z = rows.merge(t, on=KEY, suffixes=("_old", ""), validate="one_to_one")
    assert len(z) == len(rows) == len(t)
    assert (z.sites_old == z.sites).all() and (z.records_old == z.records).all()
    err = {}
    for k in SCORE:
        a, b = z[k], z[k + "_old"]
        np.testing.assert_array_equal(np.isfinite(a), np.isfinite(b))
        diff = float(abs(a - b).max())
        assert diff < 1.0e-6
        err[k] = diff
    count = check_joint(t, pd.read_csv(SCORES / "intervals.csv"))
    raw = pd.concat(terms, ignore_index=True)
    records = table(HERE / "products.csv", raw)
    checks = dict(
        revision=revision,
        script=digest(Path(__file__)),
        published=digest(SCORES / "receipt.json"),
        scores=len(t),
        max_abs=err,
        sign_flip_checks=count,
        products=records,
        identity=digest(Z / "associations/orthogonal.py"),
    )
    print(checks)
    write(HERE / "verification.json", checks)


if __name__ == "__main__":
    run()
