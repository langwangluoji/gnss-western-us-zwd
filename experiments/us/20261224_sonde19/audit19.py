"""Numerical checks independent of score19.py, plus public provenance without station series."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from baseline19 import krige
from fetch import ids, root, url
from profiles19 import integrate

here = Path(__file__).resolve().parent
cfg = json.loads((here / "protocol.json").read_bytes())
data = root.parent / "data_v1"
contract = root.parent / "tongji_v3/formal_01/contract.json"
static = np.load(data / "geometry.npz")["train"]
sp = json.loads(contract.read_bytes())["split"]
obs = pd.read_csv(root / "sonde19_matches.csv")
assert len(obs) == 5886 and obs.paired.sum() == 5878
assert set(obs.loc[~obs.paired, "time"].str[:13]) == {"2019-12-04 00"}
assert obs.integral.count() == 5488 and obs[obs.paired].integral.count() == 5481
assert abs((obs.integral - obs.local).abs().median() - 0.43963) < 0.0001
assert obs[["site", "hour"]].drop_duplicates().shape[0] == len(obs)
s = pd.read_csv(root / "sites.csv")
index = s.set_index("site").index.get_indexer(obs.site)
score = pd.read_csv(here / "scores.csv").set_index(["sample", "arm", "h"])
weights = {}
diffmax = 0.0
# Different, direct indexing for every match, per-arm, per-seed, per-layout.
for arm in ["control", "cut", "graph", "joint", "base", "kriging", "persist"]:
    identical = []
    for key in cfg["layouts"]:
        for seed in cfg["seeds"]:
            zfile = "control" if arm == "persist" else arm
            name = f"{zfile}_{seed}_{key}" if arm != "kriging" else f"kriging_{key}"
            with np.load(root / (name + ".npz")) as z:
                use = np.array(sp["layouts"][key])
                assert set(z["ids"]) <= set(sp["fit"])
                if arm == "cut":
                    km = (
                        np.linalg.norm(
                            static[use, None, :2] - z["q"][None, :, :2], axis=-1
                        )
                        * 1000
                    )
                    use = use[np.all(km >= 25, axis=1)]
                np.testing.assert_array_equal(z["ids"], use)
                if arm != "kriging":
                    weights[name] = str(z["digest"])
                t = pd.Index(z["times"])
                x = z["p"].astype(float)
                y = []
                for h in range(7):
                    row = t.get_indexer(obs.hour - h)
                    assert (row >= 0).all()
                    y.append(
                        x[row, index]
                        if arm == "kriging"
                        else x[row, index, 0 if arm == "persist" else h]
                    )
                identical.append(np.stack(y, axis=-1))
    pred = np.stack(identical)
    for h in range(7):
        np.testing.assert_allclose(
            pred[:, :, h].mean(0), obs[f"{arm}_mean_h{h}"], atol=1e-6
        )
        for sample, ref in [("paired", "local"), ("igra", "integral")]:
            ix = obs.paired & obs[ref].notna()
            errors = pred[:, ix, h].T - obs.loc[ix, ref].values[:, None]
            macro = (
                np.sqrt(pd.DataFrame(errors**2).groupby(index[ix]).mean())
                .to_numpy()
                .mean()
            )
            diffmax = max(diffmax, abs(macro - score.loc[(sample, arm, h), "macro"]))
assert diffmax < 3e-6
# Constant field interpolation + a column with a known, uniform wet refractivity.
rng = np.random.default_rng(7)
g = rng.normal(size=(30, 8))
g[:, 2] = 0
np.testing.assert_allclose(krige(g, g[:2], np.full((2, 30), 100.0))[0], 100.0)
p = np.geomspace(1000, 150, 20)
col = np.c_[
    np.arange(20) == 0,
    p,
    np.zeros(20),
    np.zeros(20),
    np.full(20, 50),
    np.full(20, -999.0),
]
e = 6.112 * 0.5
expected = (
    0.001
    * (22.1 * e / 273.15 + 373900 * e / 273.15**2)
    * 287.05
    * 273.15
    / 9.780327
    * np.log(1000 / 150)
)
np.testing.assert_allclose(integrate(col, 0, 0, 0)["integral"], expected, rtol=0.01)
assert integrate(col[:12], 0, 0, 0)["qc"] == "top"
assert integrate(col[1:], 0, 0, 0)["qc"] == "surface"
assert integrate(col, 100, 0, 0)["qc"] == "height"


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


paths = [data / k for k in ["train.npy", "geometry.npz", "hours.npy", "split.csv"]] + [
    contract,
    root.parent / "dem_v1/us_nga_egm96_15.tif",
    Path(
        "artifacts/legacy_layout/research_pipeline/studies/us_dense_zwd_20261105_v1/02_data/processed/gnss_field_server_v1/geometry.npz"
    ),
    Path(
        "research/engine/results/20261125_temporal_continuous_data/coast_source/ne_50m_coastline.geojson"
    ),
]
paths += [Path("data/data/2019") / ("USM000" + i + "_met") for i in ids] + list(
    (root / "noaa").glob("*.txt")
)
paths += list(root.glob("*.npz")) + list(root.glob("*.csv"))
paths += [
    p.relative_to(Path.cwd())
    for p in here.iterdir()
    if p.suffix in (".py", ".csv", ".png") or p.name == "protocol.json"
]
meta = dict(
    base_commit="fb3ccb2706a2eea031af49dbe8c3c7fa333da426",
    source=url + "data-por/<site>-data.txt.zip",
    max_macro_check_mm=diffmax,
    weights=weights,
    sha256={p.as_posix(): sha(p) for p in sorted(paths)},
)
(here / "provenance.json").write_text(
    json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf8"
)
print("Verified 98 macro scores, max difference", diffmax, "mm,", len(paths), "digests")
