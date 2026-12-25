"""Inventory of illustrative fields, separate from accuracy comparisons."""

import numpy as np
import pandas as pd
from domain import ROOT, HERE, WORK, STORE, read, digest

SOURCE = HERE / "field_maps"
LOCAL = STORE / "maps"


def evidence(inventory=False):
    record = SOURCE / "map_samples.json"
    if inventory and not record.is_file():
        return dict(pending=[record.name])
    files = {
        p.relative_to(ROOT).as_posix(): digest(p)
        for p in SOURCE.iterdir()
        if p.suffix in (".py", ".csv", ".json")
    }
    grid = read(SOURCE / "geometry.json")
    assert all(digest(ROOT / k) == v for k, v in grid["inputs"].items())
    assert grid["reference"] == digest(STORE / "references.npz")
    assert grid["grid"] == digest(LOCAL / "grid.npz")
    d = pd.read_csv(SOURCE / "map_estimates.csv", dtype={"model": str})
    assert set(d.model) == {"111", "continued"} and len(d) == 5
    for row in d.itertuples():
        assert row.driver == digest(
            SOURCE / "predict_maps.py"
        ) and row.network == digest(WORK / "core/wet_field.py")
        assert row.inference == digest(HERE / "predict.py") and row.seed == 17
        assert row.weights == read(STORE / f"predicted/{row.model}_17.json")["weights"]
        assert (
            row.estimates == digest(LOCAL / f"{row.model}.npz")
            and row.max_change < 0.001
        )
    doc = read(record)
    assert all(digest(HERE / k) == v for k, v in doc["inputs"].items())
    assert doc["program"] == digest(SOURCE / "samples.py") and doc["summary"] == digest(
        SOURCE / "map_summaries.csv"
    )
    cases = pd.read_csv(SOURCE / "cases.csv")
    assert len(doc["cases"]) == len(cases) == 4
    for i, row in enumerate(doc["cases"]):
        p = LOCAL / f"draws_{i}.npz"
        assert (
            digest(p) == row["sha"]
            and row["ts"] == cases.hour.iat[i]
            and row["index"] == i
        )
        with np.load(p) as pkt:
            assert int(pkt["ts"]) == row["ts"]
            assert pkt["sd"].min() > 0
            for k in ("neural", "independent", "field_ml", "combined"):
                assert pkt[k].shape == (3155, 7, 8) and np.isfinite(pkt[k]).all()
    return dict(programs=files)
