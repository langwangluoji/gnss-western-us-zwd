"""CPU scoring for the two predeclared 111 comparisons. Use aggregate outputs only."""
from background_models import HERE, ARMS, WORK, ARCH, PREVIOUS, core_sha256, read, digest, table
import numpy as np
import pandas as pd
import scores


def records():
    lock = read(HERE / "lock.json")
    assert lock["core"] == core_sha256 and lock == read(WORK / "lock.json")
    assert lock["calendar"] == read(PREVIOUS / "lock.json")["climate"]
    for name, sha in lock["sources"].items():
        assert digest(HERE.parent / name) == sha
    for tag in ARMS:
        pilot = read(HERE / f"pilot_{tag}.json")
        assert pilot["passed"] and max(pilot["change"]) <= 1
        training = read(HERE / f"training_{tag}.json")
        for seed in scores.SEEDS:
            rec = training[str(seed)]
            folder = WORK / f"{tag}_{seed}"
            assert rec == read(folder / "receipt.json") and rec["seed"] == seed
            assert rec["lock"] == digest(HERE / "lock.json") and rec["steps"] == 26000
            for k, name in [("dev","errors.npz"), ("weights","final.pt"), ("curve","log.jsonl")]:
                assert rec[k] == digest(folder / name)


def summarize(folder):
    groups = pd.read_csv(folder / "strata.csv", dtype={"model":str})
    ix = ["density","group","bin","layout","seed","sites","n"]
    paired = groups.pivot(index=ix, columns="model", values="macro").reset_index()
    assert set(groups.model) == {"111", *ARMS} and not paired.isna().any().any()
    for tag in ARMS:
        paired[tag+"_change"] = paired[tag] - paired["111"]
    summary = paired.groupby(ix[:3]).agg(
        members=("n","size"), min_sites=("sites","min"), max_sites=("sites","max"),
        min_n=("n","min"), max_n=("n","max"), original=("111","mean"),
        feature=("feature","mean"), residual=("residual","mean"),
        feature_change=("feature_change","mean"), residual_change=("residual_change","mean"))
    table(folder / "groups.csv", summary.reset_index())


def main():
    records()
    scores.WORK, scores.HERE = WORK, HERE
    folder = HERE / "paired"
    scores.evaluate(list(ARMS), folder)
    summarize(folder)
    import contrasts
    assert contrasts.HERE == ARCH
    contrasts.WORK = HERE
    contrasts.run(list(ARMS), folder)
    from secondary import main as same_background
    same_background()


if __name__ == "__main__":
    main()
