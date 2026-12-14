"""Read only fully completed paired arms. Never activate formal training."""

import json
import numpy as np
import pandas as pd
from terrain_cache import RUN, SPEC


def paired():
    scores = {}
    timings = {}
    for arm in SPEC["arms"]:
        paths = [RUN / f"{arm}_{s}.json" for s in SPEC["seeds"]]
        if not all(p.exists() for p in paths):
            continue
        data = [json.loads(p.read_bytes()) for p in paths]
        df = pd.DataFrame([v for item in data for v in item["scores"]])
        assert set(df.model) == {arm} and len(df) == 42
        assert len(df.drop_duplicates(["seed", "layout", "h"])) == 42
        scores[arm] = df.groupby(["seed", "h"])[["site", "near", "near_common"]].mean()
        timings[arm] = np.mean([r["query1000_ms"] for r in data])
    rows = []
    for arm, table in scores.items():
        ref = "T" if SPEC["arms"][arm][0] else "Z"
        if ref == arm or ref not in scores:
            continue
        diff = table - scores[ref]
        assert np.isfinite(diff.values).all()
        primary = diff.xs(6, level="h").near
        mean = diff.groupby("h").mean()
        guard = max(mean.loc[0].max(), mean.loc[6, ["site", "near_common"]].max())
        rows.append(
            dict(
                arm=arm,
                ref=ref,
                delta17=primary.loc[17],
                delta42=primary.loc[42],
                delta=primary.mean(),
                worst_guard=guard,
                ms=timings[arm],
                passes=bool(
                    primary.max() < 0
                    and primary.mean() <= -SPEC["screen_gain_mm"]
                    and guard <= SPEC["noninferiority_margin_mm"]
                ),
            )
        )
    print("Completed arms:", list(scores))
    if rows:
        df = pd.DataFrame(rows)
        print(df.to_string(index=False))
        if len(scores) == len(SPEC["arms"]):
            df.to_csv(RUN / "g2.csv", index=False)
            for ref in ["Z", "T"]:
                options = df[(df.ref == ref) & df.passes]
                if len(options):
                    options = options[options.delta < options.delta.min() + 0.01]
                    print(ref, "candidate", options.sort_values("ms").iloc[0].arm)
                else:
                    print(ref, "stop")


if __name__ == "__main__":
    paired()
