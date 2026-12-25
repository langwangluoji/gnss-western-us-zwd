"""Optional integration check on the real layout with fabricated labels.

Only uses the reference snapshot, issue grid, masks and already issued forecasts.
No target station archive functions are imported. Run explicitly from project root.
"""

from pathlib import Path
from time import monotonic
import tempfile
import numpy as np

from domain import STORE, inputs, utc
from catalog import SEEDS, PRED
from geostatistics import FILE
from point_analysis import removal_scores
from joint_validation import evaluate as joint
from increments import evaluate as structure
from moment_intervals import evaluation as uncertainty, fits


def check(moments=True):
    assert not (STORE / "verification").exists()
    sample = inputs()
    rng = np.random.default_rng(125390)
    with np.load(FILE) as src:
        base = src["kriging"]
    y = base[..., None] + rng.normal(size=(*base.shape, 7)) * 14.0
    y[rng.uniform(size=y.shape) < 0.035] = np.nan
    y[:, 2] = np.nan
    y[:150, 1:25] = np.nan
    y[110:112, :, :] = np.nan
    lat = 38 + sample["q"][:, 1] * 8
    t = monotonic()
    c, i = removal_scores(sample, y, draws=200)
    assert np.isfinite(c.macro).all()
    print("synthetic removal", len(c), len(i), round(monotonic() - t, 2), flush=True)
    if moments:
        outer = []
        for seed in SEEDS:
            with np.load(PRED / f"continued_{seed}.npz") as f:
                frame = structure(sample["ts"], sample["q"], y, f["p"])
            outer.append(frame[(frame.center == "raw") & (frame.design != "rolling")])
        print(
            "synthetic increments", len(outer[0]), round(monotonic() - t, 2), flush=True
        )
        reps = uncertainty(sample, y, fits())
        for key in (
            "observed_gamma",
            "point_gamma",
            "error_gamma",
            "projection",
            "point_corr",
        ):
            for r in reps[reps.name == key].itertuples():
                values = []
                for f in outer:
                    match = f[
                        (f.design == r.design) & (f.h == r.h) & (f.band == r.band)
                    ]
                    assert len(match) == 1 and match.records.item() == r.records
                    values.append(match[key].item())
                np.testing.assert_allclose(
                    r.estimate, np.mean(values), rtol=5.0e-10, atol=2.0e-9
                )
        print(
            "synthetic crossed moments",
            len(reps),
            round(monotonic() - t, 2),
            flush=True,
        )
    sub = dict(sample, ts=sample["ts"][sample["ts"] < utc("2025-02-01")])
    paths = {}
    with tempfile.TemporaryDirectory(dir=STORE, prefix="fixture_") as root:
        for seed in SEEDS:
            path = Path(root) / f"issued_{seed}.npz"
            with np.load(PRED / f"continued_{seed}.npz") as f:
                np.savez(path, **{k: f[k][: len(sub["ts"])] for k in f.files})
            paths[seed] = path
        result = joint(
            sub, y[: len(sub["ts"])], lat, paths, Path(root) / "fixture", draws=100
        )
        assert set(result["field"].group) == {"network", "south", "north"}
        assert result["pair_ci"].estimate.notna().all()
        print(
            "synthetic joint",
            len(result["pair_ci"]),
            round(monotonic() - t, 2),
            flush=True,
        )


if __name__ == "__main__":
    check()
