"""Post hoc comparison with the prespecified graph at three 2019 densities.

One family spans all 38 alternatives and all three layouts of network density.
Only existing fit residuals enter the calculation. No new-site observations.
"""
import numpy as np
import pandas as pd

from catalog import DEVS, SEEDS
from dev_statistics import dev_data, get
from domain import HERE, table
from resampling import Blocks, DRAWS, stats
from review_ml import StationScore
from route_scores import ROUTES, FITS, inspect_training


def compare(panel):
    shifts = {
        f"{density}/{name}": value - panel[density, "111"]
        for (density, name), value in panel.items()
        if name != "111"
    }
    ci = stats(shifts, simultaneous=list(shifts)).set_index("name")
    rows = []
    for (density, name), samples in panel.items():
        score = float(samples[0])
        count = sum(
            int(other[0] < score)
            for (d, tag), other in panel.items()
            if d == density and tag != name
        )
        extra = {} if name == "111" else ci.loc[f"{density}/{name}"].to_dict()
        rows.append(dict(density=density, model=name, now=score, rank=count+1, **extra))
    return pd.DataFrame(rows).sort_values(["density", "now", "model"])


def run():
    inspect_training()
    ts, q, y, labels = dev_data()
    score = StationScore(Blocks(ts, q, draws=DRAWS), np.isfinite(y))
    keys = (*DEVS, *ROUTES)
    assert len(keys) == len(set(keys)) == 39
    original = pd.read_csv(HERE / "development_detail.csv", dtype={"model": str})
    routes = pd.read_csv(HERE / "route_development.csv", dtype={"model": str})
    raw = pd.concat([original, routes[routes.model.isin(ROUTES)]])
    raw = raw.set_index(["model", "seed", "layout"])
    assert raw.index.is_unique and len(raw) == 39*18
    grouped = {}
    for name in keys:
        for seed in SEEDS:
            if name in ROUTES:
                with np.load(FITS / f"{name}_{seed}" / "errors.npz") as archive:
                    np.testing.assert_array_equal(archive["origins"], ts)
                    np.testing.assert_array_equal(archive["layouts"], labels)
                    errors = archive["errors"]
            else:
                errors, _ = get(name, seed, ts, labels)
            for block, label in zip(errors, labels, strict=True):
                row = raw.loc[(name, seed, label)]
                d = round(100 * float(label.split("_")[-1]))
                assert d == row.density
                samples = score.lead(block[..., 0], 0)[:, 0]
                np.testing.assert_allclose(samples[0], row["now"], rtol=1e-9)
                grouped.setdefault((d, name), []).append(samples)
    assert len(grouped) == 117 and {len(x) for x in grouped.values()} == {6}
    result = compare({key: np.mean(x, 0) for key, x in grouped.items()})
    checked = result[result.model != "111"]
    assert len(checked) == 114 and (checked.valid_draws == DRAWS).all()
    assert checked.critical.nunique() == 1
    table(HERE / "review_selection.csv", result)
    print(result[(result["rank"] == 1) | (result.model == "111")].to_string(index=False))
    print("Intervals below zero:", (checked.sim_hi < 0).sum())


if __name__ == "__main__":
    run()
