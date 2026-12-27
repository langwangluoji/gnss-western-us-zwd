"""Score the sole primary contrast. Run in a separate CPU process after training."""
import argparse
import hashlib
import numpy as np
import pandas as pd
from climate import (HERE, OUT, ARCH, START, core_sha256, digest, read, table,
                     prepare, GRID_SHA256)
import scores


def calendar_data():
    lock = read(HERE / "lock.json")
    assert lock["core"] == core_sha256 and lock["grid"] == GRID_SHA256
    for name, sha in lock["sources"].items():
        assert digest(HERE.parent / name) == sha, name
    raw = prepare()
    assert hashlib.sha256(raw[1].tobytes()).hexdigest() == lock["climate"]
    return raw


def standalone(raw, ts, q, y):
    pos, field, day = raw
    np.testing.assert_array_equal(pos[-len(q):], q)
    valid_hours = ts[:, None] + np.arange(7) - START
    assert valid_hours.min() >= 0 and valid_hours.max() < len(day)
    background = field[day[valid_hours], -len(q):].transpose(0, 2, 1)
    err = background.astype(float) - y
    np.testing.assert_array_equal(np.isfinite(err), np.isfinite(y))
    row = dict(zip(scores.ENDPOINTS, scores.direct(err[None])[0]))
    row.update(n=np.isfinite(err[..., 0]).sum(), sites=np.isfinite(err[..., 0]).any(0).sum())
    return pd.DataFrame([row])


def matched_groups(folder):
    keys = ["density", "group", "bin"]
    frame = pd.read_csv(folder / "strata.csv", dtype={"model": str})
    panel = frame.pivot(index=keys + ["seed", "layout", "sites", "n"],
                        columns="model", values="macro").reset_index()
    assert not panel.isna().any().any()
    panel["delta"] = panel.gpt3 - panel["111"]
    # Station counts vary with layouts. Report the range, not a sum over replicas.
    result = panel.groupby(keys).agg(
        members=("delta","size"), min_sites=("sites","min"), max_sites=("sites","max"),
        min_n=("n","min"), max_n=("n","max"), baseline=("111","mean"),
        gpt3=("gpt3","mean"), delta=("delta","mean"))
    table(folder / "groups.csv", result.reset_index())


def main(only):
    ts, q, y, _ = scores.dev_data()
    climate = standalone(calendar_data(), ts, q, y)
    print("GPT3 only", climate.to_string(index=False), flush=True)
    table(HERE / "standalone.csv", climate)
    if only:
        return
    for arm, rec in read(HERE / "training.json").items():
        assert rec["steps"] == 26000 and rec["lock"] == digest(HERE / "lock.json")
        assert rec["dev"] == digest(OUT / arm / "errors.npz")
    scores.WORK, scores.HERE = OUT, HERE
    scores.evaluate(["gpt3"], HERE / "paired")
    matched_groups(HERE / "paired")
    import contrasts
    # contrasts uses its own WORK to bound the output and scores.WORK for inputs.
    # Its HERE must stay at the original source directory to hash the reader.
    assert contrasts.HERE == ARCH
    contrasts.WORK = HERE
    contrasts.run(["gpt3"], HERE / "paired")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--standalone", action="store_true")
    main(parser.parse_args().standalone)
