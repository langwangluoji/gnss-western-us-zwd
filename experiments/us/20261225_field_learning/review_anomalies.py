"""Local ZWD contrasts after removing the calendar-month mean of each pair.

Retrospective score on existing 2019 development residuals only. Both the
observed and the reconstructed contrasts use the same paired observation times,
each centred on its own monthly mean. Neither mean is an input to a model.
"""

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

from dev_statistics import dev_data, get
from domain import HERE, table
from review_structure import EDGES

MODELS = ("111", "101", "011", "001", "attention", "full_relative")
MIN_COUNT = 6


def energies(actual, estimate, threshold=MIN_COUNT):
    """Rows are issue times within a month. Columns are pairs."""
    mask = np.isfinite(actual)
    np.testing.assert_array_equal(mask, np.isfinite(estimate))
    n = mask.sum(0)
    keep = n >= threshold
    y = np.where(mask, actual, 0.0)[:, keep]
    m = np.where(mask, estimate, 0.0)[:, keep]
    n = n[keep]
    raw = np.array([(y*y).sum(), (m*m).sum(), (y*m).sum(), ((y-m)**2).sum()])
    y = y - mask[:, keep] * (y.sum(0) / n)
    m = m - mask[:, keep] * (m.sum(0) / n)
    detrended = np.array([(y*y).sum(), (m*m).sum(), (y*m).sum(), ((y-m)**2).sum()])
    return n.sum(), keep.sum(), np.stack([raw, detrended])


def summary(n, sums):
    obs, pred, dot, residual = sums
    assert n > 0 and obs > 0
    ratio = pred / obs
    alignment = dot / np.sqrt(pred*obs) if pred > 0 else 0.0
    skill = 1 - residual / obs
    np.testing.assert_allclose(skill, 2*alignment*np.sqrt(ratio)-ratio, atol=2e-12)
    return dict(observed=obs/(2*n), predicted=pred/(2*n), amplitude_ratio=ratio,
                alignment=alignment, rmse=np.sqrt(residual/n), skill=skill)


def panel(time, q, y, estimate, h):
    months = (time + h).astype("datetime64[h]").astype("datetime64[M]")
    blocks = [np.flatnonzero(months == m) for m in np.unique(months)]
    pairs = np.triu_indices(len(q), 1)
    d = pdist(q[:, :2].astype(float)) * 1000
    enough = np.isfinite(y).sum(0) >= 120
    for lo, hi in zip(EDGES, EDGES[1:]):
        take = (d > lo) & (d <= hi) & enough[pairs[0]] & enough[pairs[1]]
        u, v = [p[take] for p in pairs]
        n, groups = 0, 0
        total = np.zeros((2,4), dtype=float)
        for ii in blocks:
            a = y[ii]
            b = estimate[ii]
            count, nn, sums = energies(a[:,u]-a[:,v], b[:,u]-b[:,v])
            n += count
            groups += nn
            total += sums
        assert total[0,0] >= total[1,0] - 1e-9
        for label, item in zip(("raw", "centred"),total):
            yield dict(lead=h, lo_km=lo, hi_km=hi, records=n, pair_months=groups,
                       scale=label, **summary(n,item))


def main():
    ts, q, y, labels = dev_data()
    y = y.astype(float)
    layouts = [i for i,k in enumerate(labels) if k.endswith("_0.2")]
    assert len(layouts) == 3
    rows = []
    for name in MODELS:
        for seed in (17,42):
            errors, _ = get(name, seed, ts, labels)
            for j in layouts:
                for h in (0,6):
                    a = y[...,h]
                    b = a + errors[j,...,h]
                    np.testing.assert_array_equal(np.isfinite(a), np.isfinite(errors[j,...,h]))
                    rows.extend(dict(model=name,seed=seed,layout=labels[j],**row)
                                for row in panel(ts,q,a,b,h))
    raw = pd.DataFrame(rows)
    common = ["lead", "lo_km", "hi_km", "scale"]
    check = raw.groupby(common)[["records","pair_months","observed"]].nunique()
    assert (check == 1).all().all()
    groups = ["model", *common, "records", "pair_months"]
    assert (raw.groupby(groups).size()==6).all()
    agg = raw.drop(columns=["layout","seed"]).groupby(groups, as_index=False).mean()
    table(HERE / "review_anomaly_members.csv", raw)
    table(HERE / "review_anomalies.csv", agg)
    print(agg[(agg.hi_km==25) & (agg.model=="111")].round(5).to_string(index=False))


if __name__=="__main__":
    main()
