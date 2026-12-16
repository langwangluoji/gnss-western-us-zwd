"""Verify paired inputs and compute matched scores without editing v4.0."""

import sys, csv, hashlib
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
v40 = here.parent / "20261216_v40_evolution"
sys.path.insert(0, str(v40))
import report as r

out = r.root / "v42_physics"
base = r.root / "v40_evolution"
arms = ["off", "noadv", "nodiff", "nosource", "nofeedback"]


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def main():
    assert (out / "wrapper.txt").read_text() == hashlib.sha256(
        (here / "ablate.py").read_bytes() + (v40 / "outages.py").read_bytes()
    ).hexdigest()
    ref = np.load(base / "robustphysics_17/errors.npz")
    assert np.all(
        ref["origins"].astype("datetime64[h]").astype("datetime64[Y]").astype(str)
        == "2019"
    )
    old = {f"{x['arm']}_{x['seed']}": x for x in read(v40 / "runs.csv")}
    done = []
    counts = None
    manifest = []
    for a in ["robustphysics", "latest", "robust"] + arms:
        for seed in (17, 42):
            folder = (out if a in arms else base) / f"{a}_{seed}"
            marker = folder / "done"
            assert marker.read_text() == old["robustphysics_17"]["code_sha256"]
            done.append(marker)
            if a not in arms:
                for file, key in [
                    ("errors.npz", "error_sha256"),
                    ("final.pt", "final_sha256"),
                ]:
                    assert sha(folder / file) == old[folder.name][key]
            raw = read(folder / "by_origin.csv")
            keys = [
                (x["layout"], int(x["origin"]), x["metric"], int(float(x["count"])))
                for x in raw
            ]
            if counts is None:
                counts = keys
            assert keys == counts and len(keys) == 9 * 180 * 8
            for metric in set(k[2] for k in keys):
                assert [(l, i) for l, i, m, c in keys if m == metric] == [
                    (l, i) for l in ref["layouts"] for i in range(180)
                ]
            manifest.append(
                [
                    a,
                    seed,
                    (out / "wrapper.txt").read_text() if a in arms else "v40",
                    sha(folder / "by_origin.csv"),
                ]
            )
    r.here = here
    r.folders = lambda: done
    r.refs = lambda a: (
        arms + ["latest", "robust"]
        if a == "robustphysics"
        else (["off"] if a in arms[1:] else [])
    )
    r.save("manifest.csv", "arm seed wrapper_sha256 probability_sha256", manifest)
    r.points()
    r.summarize()
    rows = []
    for a in ["robustphysics"] + arms:
        for seed in (17, 42):
            folder = (out if a in arms else base) / f"{a}_{seed}"
            e = np.load(folder / "errors.npz")["errors"][1::3]
            for j, b in enumerate(e):
                h = r.macro(b[None])
                rows.append([a, seed, j, *np.round([h[0], h[1:].mean(), h[-1]], 6)])
    r.save("layouts.csv", "arm seed layout h0 mean1_6 h6", rows)
    assert len(read(here / "runs.csv")) == 16
    print("Verified 16 runs")


if __name__ == "__main__":
    main()
