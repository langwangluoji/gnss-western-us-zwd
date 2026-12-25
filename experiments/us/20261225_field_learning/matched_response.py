"""Compare attention and input sensitivity on exactly the same query-time rows."""

import numpy as np
import pandas as pd

from domain import HERE, STORE, digest, inputs, read, table
from catalog import SEEDS
from geostatistics import FILE
from probe_summary import groups, dynamic, terrain


def match(record, packet):
    idx = packet["ix"]
    chosen = packet["chosen"]
    assert len(idx) == 134 and chosen.shape == (134, 12)
    assert np.all(np.diff(idx) > 0)
    assert all(len(set(row)) == len(row) for row in chosen)
    at = packet["readout"][np.arange(len(idx))[:, None], chosen].reshape(
        -1, 7, len(record["query_variables"])
    )
    grad = packet["summary"].astype(float)
    assert len(at) == len(grad) == 1608
    np.testing.assert_allclose(grad[..., 8:].sum(-1), 1.0, atol=2e-6, rtol=1e-6)
    np.testing.assert_allclose(packet["space"].sum(-1), 1.0, atol=2e-6, rtol=1e-6)
    a = {
        k: at[..., [0, 6], i].astype(float)
        for i, k in enumerate(record["query_variables"])
    }
    v = {k: grad[..., i] for i, k in enumerate(record["sensitivity_variables"])}
    assert np.all(a["d90"] >= a["d50"] - 1e-4) and np.all(v["d90"] >= v["d50"])
    return a, v


def summarize():
    record = read(HERE / "probe_audit.json")
    sample = inputs()
    with np.load(FILE) as source:
        conditions = dynamic(sample, source)
    rows = []
    cases = None
    for seed in SEEDS:
        p = STORE / f"probes/diagnostic_{seed}.npz"
        assert digest(p) == record["results"][str(seed)]["data"]
        with np.load(p) as data:
            idx = data["ix"]
            pick = data["chosen"]
            a, v = match(record, data)
        if cases is not None:
            np.testing.assert_array_equal(idx, cases[0])
            np.testing.assert_array_equal(pick, cases[1])
        cases = (idx, pick)
        shape = (len(idx), len(sample["q"]))
        cov = terrain(sample["q"])
        for label in ("nearest_km", "height_gap_m", "variation_6h", "observed_100km"):
            key, names = conditions[label]
            cov[label] = (key[idx], names)
        for group, part, mask in groups(shape, cov):
            ok = mask[np.arange(len(idx))[:, None], pick].ravel()
            if ok.sum() < 12:
                continue
            for t, lead in enumerate((0, 6)):
                for key in ("d50", "d90", "within100"):
                    x = a[key][ok, t]
                    y = v[key][ok, t]
                    # The distance norm can differ by a few float32 ulps.
                    tol = 1.0e-5 if key == "within100" else 0.01
                    corr = (
                        np.corrcoef(x, y)[0, 1]
                        if min(x.std(), y.std()) > 1.0e-8
                        else np.nan
                    )
                    rows.append(
                        dict(
                            seed=seed,
                            group=group,
                            level=part,
                            lead=lead,
                            measure=key,
                            n=len(x),
                            read=float(x.mean()),
                            jacobian=float(y.mean()),
                            difference=float((y - x).mean()),
                            median_difference=float(np.median(y - x)),
                            larger=float((y > x + tol).mean()),
                            equal=float((np.abs(x - y) <= tol).mean()),
                            correlation=corr,
                        )
                    )
    df = pd.DataFrame(rows)
    keys = ["group", "level", "lead", "measure"]
    assert df.groupby(keys).size().eq(2).all()
    agg = df.drop(columns="seed").groupby(keys, sort=False, as_index=False).mean()
    np.testing.assert_allclose(
        agg.jacobian - agg.read, agg.difference, rtol=1e-7, atol=1e-8
    )
    raw = pd.read_csv(HERE / "mechanism_averages.csv")
    g = raw[(raw.type == "derivative") & (raw.group == "all")]
    for row in agg[agg.group == "all"].itertuples():
        u = g[(g.lead == row.lead) & (g.measure == row.measure)].iloc[0]
        np.testing.assert_allclose(u["mean"], row.jacobian, rtol=1e-8, atol=1e-7)
    table(HERE / "response_members.csv", df)
    table(HERE / "response_matched.csv", agg)
    print(agg[agg.group == "all"].round(3).to_string(index=False))


if __name__ == "__main__":
    summarize()
