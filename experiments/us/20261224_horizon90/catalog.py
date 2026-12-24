"""Publish fixed static metadata and digests, with no observed values."""

import json

import numpy as np
import pandas as pd
from bank import BPATH
from daily import CONTRACT, DATA, HERE, LAYOUTS, META, OUT, dump, sha, stations
from state import PREP


def freeze_stations():
    original = json.loads(CONTRACT.read_bytes())["split"]
    description = {
        "fit": original["fit"],
        "layouts": LAYOUTS,
        "contract_sha256": sha(CONTRACT),
        "candidate_headers_sha256": sha(META),
        "source_split_sha256": sha(DATA / "split.csv"),
        "source_geometry_sha256": sha(DATA / "geometry.npz"),
        "role_index": "All indices start at 0 within train, in registration order.",
    }
    dump(description, HERE / "layouts.json")
    frames = []
    with np.load(DATA / "geometry.npz") as g:
        for k in ["train", "dev", "test"]:
            f = pd.read_csv(DATA / "split.csv")
            f = f[f.role == k].reset_index(drop=True)
            assert np.array_equal(f.station.values, g[k + "_ids"].astype(str))
            a = g[k]
            for i, v in enumerate(
                [
                    "sx",
                    "sy",
                    "sz",
                    "slope_e",
                    "slope_n",
                    "rough500",
                    "dheight",
                    "coast500",
                ]
            ):
                f[v] = a[:, i].astype("f8")
            frames.append(f)
    p = HERE / "station_geometry.csv"
    pd.concat(frames).to_csv(p, index=False, float_format="%.17g")
    d = pd.read_csv(p, float_precision="round_trip")
    pd.testing.assert_frame_equal(
        pd.concat(frames, ignore_index=True), d, check_exact=True, check_dtype=False
    )
    print("geometry archive", p.name, len(d), flush=True)


def archive():
    inputs = []
    for role in ["train", "dev"]:
        ids = json.loads((OUT / (role + "_input.json")).read_bytes())
        for rec in ids:
            inputs.append(
                dict(
                    role=role,
                    station=rec["id"],
                    raw_sha256=rec["sha256"],
                    valid_hours=rec["hours"],
                    valid_days=rec["days"],
                )
            )
    d = pd.DataFrame(inputs)
    assert not set(d.station) & set(stations("test").station)
    d.to_csv(HERE / "cas_development.csv", index=False)
    bank = pd.read_csv(HERE / "bank.csv")
    state = pd.read_csv(HERE / "states.csv")
    moments = pd.read_csv(HERE / "moment_inputs.csv")
    for tab, which in [(bank, "pilot"), (state, "main"), (moments, "fit")]:
        for r in tab.itertuples():
            if which == "pilot":
                dest = BPATH / f"{r.role}_{r.year}_{r.layout}.npz"
            elif which == "main":
                dest = PREP / f"{r.year}_{r.layout}.npz"
            else:
                dest = OUT / "moments" / f"{r.year}.npz"
            if sha(dest) != r.sha256:
                raise ValueError(dest.name)
    print("verified", len(bank), len(state), len(moments), "containers")


if __name__ == "__main__":
    freeze_stations()
    archive()
