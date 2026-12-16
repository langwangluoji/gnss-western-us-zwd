"""Read-only v4.0 candidate replay on the 2019 development origins."""

import sys, json, csv, hashlib
from pathlib import Path

here = Path(__file__).resolve().parent
v = here.parent / "20261216_v40_evolution"
sys.path.insert(0, str(v))
import train as tr
from outages import Robust
from evaluation import temporal
from run import orig, layouts, hours, sp
import torch as t, numpy as np

root = tr.root
out = root / "v43_evaluation"
out.mkdir(exist_ok=True)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


runs = [x for x in read(v / "runs.csv") if x["arm"] in ("blind", "robustphysics")]
assert len(runs) == 4 and len(layouts) == 9 and len(orig) == 180
assert orig.min() >= 429528 and orig.max() + 6 < 438288 and hours[-1] < 438288
assert all(set(sp["layouts"][n]) <= set(sp["fit"]) for n in layouts)
contract = dict(
    version="v4.3",
    source_commit="53d0068e10227d04c54bda73fc33af8e09399d2c",
    fit="2016-2018",
    development=2019,
    ref_end=0,
    own_lags={"blind": [], "robustphysics": [-168, -1]},
    runs=runs,
    origins_sha256=sha(root / "tongji_v3/formal_01/contract.json"),
    groups=[
        "season",
        "height1000m",
        "coast50km",
        "relief5km_sd100m",
        "slope5km_5pct",
        "history_age",
        "nearest50km",
        "height_difference500m",
    ],
    metrics=[
        "station_macro_rmse",
        "bias",
        "mae",
        "crps",
        "nll",
        "coverage50_80_90_95",
        "width90",
        "ellipse95",
    ],
    seeds_averaged_after_scoring=True,
)
lock = here / "candidates.json"
if lock.exists():
    assert json.loads(lock.read_text()) == contract
else:
    lock.write_text(json.dumps(contract, indent=2) + "\n")
audit = []
for row in runs:
    arm = row["arm"]
    name = arm + "_" + row["seed"]
    p = root / "v40_evolution" / name
    assert (
        sha(p / "final.pt") == row["final_sha256"]
        and sha(p / "errors.npz") == row["error_sha256"]
    )
    a = np.load(p / "errors.npz")
    for k, val in [("origins", orig), ("layouts", layouts)]:
        np.testing.assert_array_equal(a[k], val)
    net = (Robust(arm) if arm == "robustphysics" else tr.Memory(arm)).cuda().eval()
    net.load_state_dict(t.load(p / "final.pt", map_location="cpu", weights_only=True))
    buf = []

    def capture(module, args, res):
        s, r, f = res[2]
        buf.append(
            t.cat([s, temporal(r, f, 6).reshape(*s.shape[:-1], 1)], -1).cpu().numpy()
        )

    net.register_forward_hook(capture)
    dest = out / name
    dest.mkdir(exist_ok=True)
    e = tr.assess(net, dest)
    np.testing.assert_allclose(e, a["errors"], atol=0.002, rtol=0)
    z = np.concatenate(buf).reshape(*e.shape[:-1], 8)
    assert (
        np.isfinite(z).all() and (z[..., :7] > 0).all() and (abs(z[..., 7]) < 1).all()
    )
    np.save(dest / "scale.npy", z)
    old, new = [read(f / "by_origin.csv") for f in [p, dest]]
    keys = ["layout", "origin", "metric", "count"]
    assert len(old) == len(new) == 12960 and all(
        all(x[k] == y[k] for k in keys) for x, y in zip(old, new)
    )

    def vals(rows):
        return np.array(
            [
                [float(x[k]) / max(1, float(x["count"])) for k in x if k not in keys]
                for x in rows
            ]
        )

    np.testing.assert_allclose(vals(old), vals(new), atol=0.002, rtol=1e-5)
    audit.append(
        dict(
            model=name,
            rows=len(new),
            max_abs_mm=float(np.nanmax(abs(e - a["errors"]))),
            scale_sha256=sha(dest / "scale.npy"),
            probability_sha256=sha(dest / "by_origin.csv"),
        )
    )
    print(audit[-1], flush=True)
(here / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
