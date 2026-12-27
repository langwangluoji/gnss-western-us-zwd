"""Post hoc check: how do sparse-bin changes depend on records per site?"""
from background_models import HERE, WORK, digest, read, table, dump
import numpy as np
import pandas as pd
import scores


def main():
    scores.WORK = WORK
    ts, q, y, layouts = scores.dev_data()
    origin = read(HERE/"paired/scores.json")
    bins = list(scores.bins(ts,q,layouts))
    rows = []
    for seed in scores.SEEDS:
        errors = {}
        for tag in ("111","feature","residual"):
            e, sha = scores.errors(tag, seed, ts, layouts, np.isfinite(y))
            assert sha == origin["errors"][f"{tag}_{seed}"]
            errors[tag] = e[...,0].astype(float)
        for i,layout in enumerate(layouts):
            if not layout.endswith("_0.2"):
                continue
            for k in range(5):
                use = (bins[i]["distance_km"] == k) & np.isfinite(y[...,0])
                n = use.sum(0)
                for threshold in (1,6,24):
                    eligible = n >= threshold
                    if not eligible.any():
                        continue
                    values = {tag: np.sqrt(np.where(use,e[i]**2,0.).sum(0)[eligible] /
                                           n[eligible]).mean() for tag,e in errors.items()}
                    rows.append(dict(seed=seed, layout=layout, bin=k, minimum=threshold,
                        sites=eligible.sum(), n=n[eligible].sum(), original=values["111"],
                        feature=values["feature"], residual=values["residual"],
                        feature_change=values["feature"]-values["111"],
                        residual_change=values["residual"]-values["111"]))
    frame = pd.DataFrame(rows)
    means = frame.groupby(["bin","minimum"]).agg(
        members=("layout","size"), min_sites=("sites","min"), max_sites=("sites","max"),
        feature_change=("feature_change","mean"), residual_change=("residual_change","mean"),
        original=("original","mean"), residual=("residual","mean"),
        residual_min=("residual_change","min"), residual_max=("residual_change","max"))
    groups = pd.read_csv(HERE/"paired/groups.csv")
    ref = groups.query("density==20 and group=='distance_km'").set_index("bin")
    cols = ["feature_change","residual_change","original","residual"]
    np.testing.assert_allclose(means.xs(1,level="minimum")[cols],ref[cols],rtol=0,atol=2e-9)
    table(HERE/"distance.csv",means.reset_index())
    dump(HERE/"distance.json", dict(program=digest(__file__), scores=digest(HERE/"paired/scores.json"),
        note="Post hoc. 182 reference slots, for each distance bin require 1, 6 or 24 valid "
             "issues per station code within the bin. Average eligible station RMSE then members. "
             "Min/max change across layout-seed members, not confidence limits."))
    print(means.round(4).to_string())


if __name__ == "__main__":
    main()
