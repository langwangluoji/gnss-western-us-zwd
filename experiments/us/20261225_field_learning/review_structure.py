"""Secondary sensitivity and field-structure checks using 2019 only.

Three paired block scales and two coverage thresholds. One simultaneous family
per setting covers the seven factorial terms at reconstruction. Empirical
semivariograms are computed on held development receivers without using their
observations for conditioning. Here and throughout, aggregate member scores
after computing each score.
"""

import argparse
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from domain import HERE, table, dump, digest
from dev_statistics import dev_data, get
from resampling import (
    Blocks,
    Macro,
    FACTORIAL,
    differences,
    stats,
    DRAWS,
    ratio,
    time_sum,
)

GROUPS = [(7, 100), (14, 200), (28, 300)]
EDGES = (0, 25, 50, 100, 150, 300, 600, 1000, 5000)
MASKS = (1, 120)


def endpoint(e, macro):
    valid = macro.observed[:, :, 0]
    assert np.array_equal(np.isfinite(e), valid)
    ss = time_sum(
        np.square(np.where(valid, e, 0), dtype=float)[:, :, None], macro.blocks.t
    )
    rmse = np.sqrt(ratio(macro.expand(ss), macro.count))
    return macro.reduce(np.where(macro.keep, rmse, 0), None)[:, 0, 0, 0]


def paired(ts, q, y, bank):
    out = []
    for days, km in GROUPS:
        blocks = Blocks(ts, q, days=days, km=km)
        for m in MASKS:
            mac = Macro(blocks, np.isfinite(y[:, :, [0]]), m)
            draws = {
                k: np.mean([endpoint(e[:, :, 0], mac) for e in members], axis=0)
                for k, members in bank.items()
            }
            terms = differences(draws)
            assert len(terms) == 7
            s = stats(terms, simultaneous=list(terms))
            s = s.assign(
                days=days,
                km=km,
                minimum=m,
                eligible=int(mac.eligible.sum()),
                times=len(blocks.time),
                squares=len(blocks.space),
            )
            out.append(s)
    return pd.concat(out, ignore_index=True)


def moments(y1, y2, m1, m2):
    """Raw symmetric pair moments. All arguments are complete vectors."""
    dy = y1 - y2
    dm = m1 - m2
    de = dy - dm
    ysemi = np.mean(dy**2) / 2
    msemi = np.mean(dm**2) / 2
    esemi = np.mean(de**2) / 2
    cross = np.mean(dm * de)
    np.testing.assert_allclose(ysemi, msemi + esemi + cross, rtol=1e-10, atol=1e-9)

    def rho(a, b, gamma):
        mean = (a.mean() + b.mean()) / 2
        var = (((a - mean) ** 2).mean() + ((b - mean) ** 2).mean()) / 2
        return 1 - gamma / var if var > 0 else np.nan

    return dict(
        observed=ysemi,
        predicted=msemi,
        residual=esemi,
        cross=cross,
        ratio=msemi / ysemi if ysemi > 0 else np.nan,
        increment_rmse=np.sqrt(2 * esemi),
        rho_y=rho(y1, y2, ysemi),
        rho_m=rho(m1, m2, msemi),
        rho_e=rho(y1 - m1, y2 - m2, esemi),
    )


def structure(q, y, bank):
    pairs = np.triu_indices(len(q), 1)
    dist = pdist(q[:, :2].astype(float)) * 1000
    rows = []
    ok = np.isfinite(y)

    def add(w1, w2, info):
        a = y[w1]
        b = y[w2]
        assert np.isfinite(a + b).all()
        for name in ("111", "011", "101", "001", "attention"):
            values = []
            for e in bank[name]:
                values.append(moments(a, b, a + e[w1], b + e[w2]))
            avg = pd.DataFrame(values).mean().to_dict()
            rows.append(dict(**info, records=len(a), model=name, **avg))

    for k in (0, 6):
        enough = ok[:, :, k].sum(0) >= 120
        for lo, hi in zip(EDGES, EDGES[1:]):
            selected = (dist > lo) & (dist <= hi) & enough[pairs[0]] & enough[pairs[1]]
            a, b = [v[selected] for v in pairs]
            i, j = np.nonzero(ok[:, a, k] & ok[:, b, k])
            add(
                (i, a[j], k),
                (i, b[j], k),
                dict(
                    kind="space",
                    lead=k,
                    lo_km=lo,
                    hi_km=hi,
                    units=int(np.unique(j).size),
                ),
            )
    for k in range(1, 7):
        valid = ok[:, :, 0] & ok[:, :, k]
        mask = (ok[:, :, 0].sum(0) >= 120) & (ok[:, :, k].sum(0) >= 120)
        i, j = np.nonzero(valid & mask)
        add(
            (i, j, 0),
            (i, j, k),
            dict(
                kind="within_issue",
                lead=k,
                lo_km=0,
                hi_km=0,
                units=int(np.unique(j).size),
            ),
        )
    return pd.DataFrame(rows)


def main(write):
    ts, q, y, labels = dev_data()
    layouts = np.flatnonzero([e.endswith("_0.2") for e in labels])
    assert len(layouts) == 3
    bank = {}
    rec = {}
    for name in (*FACTORIAL, "attention"):
        members = []
        for seed in (17, 42):
            errors, sha = get(name, seed, ts, labels)
            np.testing.assert_array_equal(
                np.isfinite(errors), np.broadcast_to(np.isfinite(y), errors.shape)
            )
            rec[f"{name}_{seed}"] = sha
            members.extend(errors[layouts])
        bank[name] = members
    y = y.astype(float)
    ci = paired(ts, q, y, bank)
    target = ci[(ci.days == 14) & (ci.minimum == 1)].set_index("name")
    ref = pd.read_csv(HERE / "development_ci.csv")
    ref = ref[(ref.endpoint == "now") & (ref.sampling == "two_way")].set_index("name")
    cols = ["estimate", "lo", "hi"]
    np.testing.assert_allclose(
        target[cols], ref.loc[target.index, cols], atol=1e-9, rtol=0
    )
    print(
        ci.loc[
            ci.name.isin(("GQ", "H")),
            ["days", "minimum", "eligible", "name", "estimate", "sim_lo", "sim_hi"],
        ].round(4),
        flush=True,
    )
    raw = structure(q, y, bank)
    print(
        raw.loc[
            raw.model == "111",
            ["kind", "lead", "hi_km", "records", "ratio", "rho_y", "rho_m", "rho_e"],
        ].round(4),
        flush=True,
    )
    assert np.isfinite(raw.select_dtypes(include="number")).all().all()
    if write:
        table(HERE / "review_structure.csv", raw)
        table(HERE / "review_factorial.csv", ci)
        dump(
            HERE / "review_structure_check.json",
            dict(
                sources=rec,
                draws=DRAWS,
                groups=GROUPS,
                masks=MASKS,
                stems={
                    k: digest(HERE / k)
                    for k in (
                        "review_structure.py",
                        "resampling.py",
                        "development_ci.csv",
                    )
                },
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    main(p.parse_args().write)
