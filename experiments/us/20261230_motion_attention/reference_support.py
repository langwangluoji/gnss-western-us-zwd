"""Count available products on existing reference histories; no target values."""

import hashlib
import numpy as np
import pandas as pd
from split_reference import input_data
from world import sha, HERE, write_json

LAGS = (1, 3, 6)


def count(mask):
    assert mask.shape[-2:] == (16, 13) and mask.dtype == bool
    marginal = mask.sum(-1)
    low = marginal <= 2
    desc = {
        "reports": marginal.sum(-1),
        "complete_sites": (marginal == 13).sum(-1),
        "at_most_two_sites": low.sum(-1),
    }
    slots = mask.sum(-2)
    for d in LAGS:
        common = mask[..., :-d] & mask[..., d:]
        n = common.sum(-2)
        n_short = (common & low[..., None]).sum(-2)
        k = (n * (n - 1) // 2).sum(-1)
        uninformative = (n_short * (n_short - 1) // 2).sum(-1)
        directed = (slots[..., :-d] * slots[..., d:] - n).sum(-1)
        assert (directed >= 2 * k).all() and (k >= uninformative).all()
        for name, x in (
            ("rectangles", k),
            ("eligible", k - uninformative),
            ("products", directed),
        ):
            desc[f"{name}_{d}"] = x
            desc[name] = desc.get(name, 0) + x
    desc["retained"] = np.divide(
        2.0 * desc["rectangles"],
        desc["products"],
        out=np.full_like(desc["products"], np.nan, dtype=float),
        where=desc["products"] > 0,
    )
    return desc


def enumerate_lags(mask):
    totals = {}
    for d in LAGS:
        n = valid = total = 0
        for k in range(13 - d):
            for i in range(16):
                for j in range(16):
                    if i == j or not (mask[i, k] and mask[j, k + d]):
                        continue
                    total += 1
                    if i < j and mask[j, k] and mask[i, k + d]:
                        n += 1
                        valid += int(max(mask[i].sum(), mask[j].sum()) > 2)
        totals.update(
            {f"eligible_{d}": valid, f"rectangles_{d}": n, f"products_{d}": total}
        )
    return totals


def subset(z, columns, ref, q):
    xy = np.asarray(ref[columns, :2], dtype=np.float32) * 1000
    target = np.asarray(q[:, :2], dtype=np.float32) * 1000
    distances = ((target[:, None] - xy[None]) ** 2).sum(-1)
    data = []
    for raw in z:
        mask = np.isfinite(raw)
        ds = np.where(mask.any(-1), distances, np.inf)
        # Select 17 to detect a tie between the final retained and first excluded code.
        order = np.argsort(ds, axis=-1, kind="stable")[:, :17]
        assert np.isfinite(ds[np.arange(len(q)), order[:, -1]]).all()
        tied = (
            ds[np.arange(len(q)), order[:, 15]] == ds[np.arange(len(q)), order[:, 16]]
        )
        m = mask[order[:, :16]]
        if not data:
            check = count(m[0])
            assert all(check[k] == v for k, v in enumerate_lags(m[0]).items())
        data.append(pd.DataFrame(dict(**count(m), tied=tied.astype(int))))
    return pd.concat(data, ignore_index=True)


def main():
    ts, ids, geo, _, q, train, start = input_data()
    info = {}
    incoming = []
    for name, cols in ids.items():
        ix = ts[:, None, None] - int(start) + np.arange(-12, 1)
        obs = train[ix, cols[:, None], 0]
        assert obs.shape == (180, 182, 13)
        info[name] = hashlib.sha256(np.isfinite(obs).tobytes()).hexdigest()
        incoming.append(subset(obs, cols, geo, q).assign(layout=name))
    data = pd.concat(incoming, ignore_index=True)
    assert len(data) == 120420
    rows = []
    for key, v in [*data.groupby("layout"), ("pooled", data)]:
        for col in v.columns.drop("layout"):
            x = v[col].dropna()
            rows.append(
                dict(
                    layout=key,
                    metric=col,
                    n=len(x),
                    zero=(x == 0).sum(),
                    minimum=x.min(),
                    q05=x.quantile(0.05),
                    median=x.median(),
                    q95=x.quantile(0.95),
                    maximum=x.max(),
                    mean=x.mean(),
                )
            )
        rows.append(
            dict(
                layout=key,
                metric="retained_pooled",
                n=len(v),
                mean=2 * v.rectangles.sum() / v.products.sum(),
            )
        )
    dest = HERE / "support"
    dest.mkdir(exist_ok=True)
    t = pd.DataFrame(rows)
    t.to_csv(
        dest / "counts.csv", index=False, float_format="%.15g", lineterminator="\n"
    )
    write_json(
        dest / "manifest.json",
        dict(
            sources={
                k: sha(HERE / k)
                for k in (
                    "support_design.json",
                    "split_reference.py",
                    "reference_support.py",
                    "motion.py",
                )
            },
            tables={"counts.csv": sha(dest / "counts.csv")},
            masks=info,
            scope="Overlapping 16-code neighbourhoods, three layouts, all 223 static coordinates, 180 origins. No target values. Pooled fraction is a ratio of totals.",
        ),
    )
    print(t.query("layout=='pooled'").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
