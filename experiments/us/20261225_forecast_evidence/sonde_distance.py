"""Post-release sensitivity at sounding sites outside historical GNSS footprints."""

import numpy as np
import pandas as pd
from audit_sites import nearest, original
from catalog import H, Z, digest, read, table, write
from freeze import require_seal
from spec import YEARS, Case
from verification import ENDPOINTS, Panel, collapse, statistics

MODELS = ("season", "split", "gru", "persistence", "hole_season", "hole")


def site_distances():
    train, dev, test, ref, fit = original()
    q = read(H / "sonde_sites.csv")[["station", "sample"] + ["lat", "lon", "height"]]
    for name, r in [
        ("fit", fit),
        ("preparation", pd.concat([train, dev])),
        ("registry", pd.concat([train, dev, test])),
    ]:
        q[name + "_km"] = nearest(q, r)
    q["full"] = True
    q["fit2"] = q.fit_km >= 2
    q["preparation2"] = q.preparation_km >= 2
    q["registry2"] = q.registry_km >= 2
    q["registry5"] = q.registry_km >= 5
    return q


def main():
    require_seal()
    q = site_distances()
    bands = ["full", "fit2", "preparation2", "registry2", "registry5"]
    reports = []
    lookup = read(H / "frozen_outputs.csv").set_index("relative")
    for y in YEARS:
        c = Case("balloon", y)
        p = Panel(c)
        assert np.array_equal(p.names, q.station)
        for k in MODELS:
            f = c.path / (k + ".npy")
            assert (
                digest(f) == lookup.loc[f"forecasts/{c.path.name}/{f.name}", "sha256"]
            )
            stat = statistics(p.band(p.pred(k)), p.yband, p.keep())
            for band in bands:
                use = q[band].to_numpy()
                z = collapse(stat[use])
                reports.append(
                    pd.DataFrame(
                        dict(
                            year=y,
                            model=k,
                            sample=band,
                            nominal=use.sum(),
                            endpoint=ENDPOINTS,
                            **z,
                        )
                    )
                )
    annual = pd.concat(reports, ignore_index=True)
    scores = annual.groupby(["sample", "model", "endpoint"], as_index=False).agg(
        nominal=("nominal", "first"),
        years=("rmse", "count"),
        min_sites=("sites", "min"),
        max_sites=("sites", "max"),
        records=("records", "sum"),
        rmse=("rmse", "mean"),
        mae=("mae", "mean"),
        bias=("bias", "mean"),
    )
    scores.loc[scores.years != len(YEARS), ["rmse", "mae", "bias"]] = np.nan
    keys = ["sample", "endpoint"]
    for k in ("season", "hole_season"):
        ref = scores[scores.model == k][keys + ["rmse"]].rename(
            columns={"rmse": "base"}
        )
        scores = scores.merge(ref, on=keys, how="left", validate="many_to_one")
        scores["gain_vs_" + k] = scores.base - scores.rmse
        scores = scores.drop(columns=["base"])
    prev = read(H / "evidence/windows_summary.csv").query("region=='balloon'")
    both = scores.query("sample=='full'").merge(
        prev, on=["model", "endpoint"], validate="one_to_one", suffixes=("_a", "_b")
    )
    assert len(both) == len(MODELS) * len(ENDPOINTS)
    delta = max(
        float(np.abs(both[k + "_a"] - both[k + "_b"]).max())
        for k in ("rmse", "mae", "bias")
    )
    assert delta < 5.1e-9
    checks = dict(
        inputs=digest(Z / "separation.json"),
        source=digest(Z / "sonde_distance.py"),
        prior=digest(H / "release_receipt.json"),
        summaries_rechecked=len(both),
        worst_mm=delta,
    )
    for k, f in (
        ("distance_classes", q),
        ("distance_years", annual),
        ("distance_summary", scores),
    ):
        checks[k] = table(Z / (k + ".csv"), f)
    write(Z / "distance_check.json", checks)
    print(
        scores.query("model=='split' and endpoint in ['D1','D1-30','D1-90','D31-90']")[
            [
                "sample",
                "endpoint",
                "nominal",
                "min_sites",
                "max_sites",
                "rmse",
                "gain_vs_season",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
