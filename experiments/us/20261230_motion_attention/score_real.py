"""Re-use the immutable station panels, resampling code and metrics of 29 December."""

import argparse
import importlib.util

from transfer import DESIGN, TRAINING, WORK
from world import HERE, PRIOR, sha


def decide(ci, means):
    current = ci.query("endpoint=='now' and sampling=='two_way'").set_index("name")
    future = ci.query("endpoint=='future' and sampling=='two_way'").set_index("name")
    scores = means[means.density == 20].set_index("model").now
    rules = DESIGN["adoption"]

    def supported(name):
        row = current.loc[name]
        return bool(
            row.sim_hi < 0 and all(row[f"delta{s}"] < 0 for s in DESIGN["seeds"])
        )

    replication = {}
    eligible = []
    for b in ("111", "attention"):
        tag = b + "_S"
        key = tag + "-111"
        replication[b] = supported(tag + "-" + b + "_U")
        if (
            supported(key)
            and current.loc[key, "estimate"] <= -rules["now_gain_min_mm"]
            and future.loc[key, "estimate"] <= rules["future_cost_max_mm"]
        ):
            eligible.append(tag)
    return dict(
        replication=replication,
        both=all(replication.values()),
        eligible=eligible,
        selected=min(eligible, key=scores.get, default="111"),
    )


def validate_pairing(lock, replay, receipts):
    assert lock["seeds"] == DESIGN["seeds"] and lock["steps"] == DESIGN["steps"]
    expected = {k: sha(HERE / k) for k in TRAINING}
    expected.update(replay=sha(WORK / "replay.json"), core=replay["core"])
    assert expected == lock["sources"]
    for row in replay["controls"]:
        b, seed = row["backbone"], row["seed"]
        init = lock["starts"][f"{b}_{seed}"]["augmented"]
        assert lock["schedules"][str(seed)] == row["schedule"]
        for arm in ("U", "S"):
            record = receipts[f"{b}_{arm}_{seed}"]
            assert record["initial"] == init and record["schedule"] == row["schedule"]


def bind_score():
    spec = importlib.util.spec_from_file_location(
        "prior_score", PRIOR / "score_real.py"
    )
    s = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s)
    s.HERE = HERE
    s.WORK = WORK
    s.OUT = HERE / "real_results"
    s.DESIGN = DESIGN
    s.MODELS = DESIGN["models"]
    s.SEEDS = DESIGN["seeds"]
    s.FAMILY = DESIGN["contrasts"]
    s.TRAINING = TRAINING
    s.decisions = decide
    s.validate_pairing = validate_pairing
    return s


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baselines", action="store_true")
    bind_score().evaluate(parser.parse_args().baselines)
