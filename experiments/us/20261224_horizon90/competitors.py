"""Generate time-ordered forecasts for the nonlinear direct controls."""

import time
import numpy as np
import pandas as pd
import torch
from attention import models, infer
from compare import assess, windows
from daily import HERE, LAYOUTS, OUT, dump, sha
from forecast import reference_data, setup
from neural import features
from spec import cases
from state import DEV, get
from tree import load_trees, forward_trees

ROOT = OUT / "competitors"


def outputs(f, trees, nets):
    assert "labels" not in f
    x = features(f)

    def physical(delta):
        z = np.maximum(0.0, windows(f["mu"]) + delta * windows(f["scale"]))
        assert np.isfinite(z).all()
        return z

    v = infer(x, nets)
    return dict(
        tree=physical(forward_trees(x, trees)),
        attention=physical(v.mean(0)),
        attention17=physical(v[0]),
        attention42=physical(v[1]),
    )


def main():
    torch.set_num_threads(3)
    ROOT.mkdir(exist_ok=True, parents=True)
    t = time.monotonic()
    trees = load_trees()
    nets = models("cuda")
    rows = []
    for year in DEV:
        for key in LAYOUTS:
            f = get(year, key)
            y = f.pop("labels")
            preds = outputs(f, trees, nets)
            for k, v in preds.items():
                rows.append(
                    dict(year=year, layout=key, model=k, **assess({"labels": y}, v))
                )
            print("development", year, key, round(time.monotonic() - t, 2), flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(HERE / "competitor_dev.csv", index=False, float_format="%.7f")
    print(
        frame.groupby("model")[["D1", "D30", "D1-30", "D90", "D1-90", "D31-90"]]
        .mean()
        .round(3),
        flush=True,
    )
    receipts = []
    for p in cases(("original", "additional")):
        z, h, r, q, o = reference_data(p)
        f = setup(z, h, r, q, o)
        np.testing.assert_array_equal(p.read("harmonic"), windows(f["mu"]))
        paths = ROOT / p.path.name
        paths.mkdir(exist_ok=True)
        for key, v in outputs(f, trees, nets).items():
            if key not in ("attention", "tree"):
                continue
            dest = paths / (key + ".npy")
            np.save(dest, np.ascontiguousarray(v, dtype="f4"))
            receipts.append(dict(case=p.path.name, name=key, sha256=sha(dest)))
        print(p.path.name, round(time.monotonic() - t, 2), flush=True)
    dump(dict(files=receipts), HERE / "competitors_archive.json")


if __name__ == "__main__":
    main()
