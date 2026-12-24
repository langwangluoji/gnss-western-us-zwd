"""Direct boosted-tree regression with the exact training inputs of the neural controls."""

import json
import time

import numpy as np
import xgboost as xgb
from daily import HERE, OUT, dump, sha
from neural import NCOL, NET

ROOT = OUT / "trees"
PARAMS = dict(
    booster="gbtree",
    objective="reg:squarederror",
    tree_method="hist",
    device="cuda",
    max_depth=5,
    learning_rate=0.08,
    min_child_weight=256,
    subsample=0.55,
    colsample_bytree=0.75,
    reg_lambda=30.0,
    max_bin=96,
    seed=17,
    nthread=5,
)


def file(j):
    return ROOT / f"lead{j + 1:02}.ubj"


def train():
    ROOT.mkdir(exist_ok=True, parents=True)
    cache = NET / "training.npy"
    digest = sha(cache)
    assert digest == json.loads((NET / "cache.json").read_bytes())["sha256"]
    x = np.load(cache, mmap_mode="r")
    assert x.shape == (2879034, NCOL + 90)
    elapsed = time.monotonic()
    print("boost", xgb.__version__, len(x), flush=True)
    d = xgb.QuantileDMatrix(
        x[:, :NCOL], max_bin=PARAMS["max_bin"], nthread=PARAMS["nthread"]
    )
    print("quantized", round(time.monotonic() - elapsed, 1), flush=True)
    rows = []
    for j in range(90):
        dest = file(j)
        receipt = dest.with_suffix(".json")
        if dest.exists() and receipt.exists():
            log = json.loads(receipt.read_bytes())
            assert (
                log["sha256"] == sha(dest)
                and log["params"] == PARAMS
                and log["cache"] == digest
            )
        else:
            d.set_label(np.ascontiguousarray(x[:, NCOL + j]))
            start = time.monotonic()
            reg = xgb.train(PARAMS, d, num_boost_round=96)
            assert reg.num_boosted_rounds() == 96
            tmp = dest.with_suffix(".tmp.ubj")
            reg.save_model(tmp)
            val = reg.predict(d)
            assert np.isfinite(val).all()
            val = np.sqrt(np.mean((val - x[:, NCOL + j]) ** 2))
            dt = round(time.monotonic() - start, 3)
            log = dict(
                lead=j + 1,
                seconds=dt,
                sha256=sha(tmp),
                rmse_fit=float(val),
                params=PARAMS,
                cache=digest,
            )
            dump(log, receipt)
            tmp.replace(dest)
            del reg
        rows.append({k: log[k] for k in ("lead", "seconds", "sha256", "rmse_fit")})
        print(
            j + 1,
            round(time.monotonic() - elapsed, 1),
            round(log["rmse_fit"], 5),
            flush=True,
        )
    dump(
        dict(
            version=xgb.__version__,
            features=NCOL,
            params=PARAMS,
            rounds=96,
            cache=digest,
            trees=rows,
        ),
        HERE / "tree_runs.json",
    )


def load_trees():
    proof = json.loads((HERE / "tree_runs.json").read_bytes())
    assert proof["params"] == PARAMS and len(proof["trees"]) == 90
    models = []
    for i, item in enumerate(proof["trees"]):
        assert item["lead"] == i + 1 and sha(file(i)) == item["sha256"]
        net = xgb.Booster()
        net.load_model(file(i))
        net.set_param({"device": "cpu", "nthread": 5})
        models.append(net)
    return models


def forward_trees(x, nets):
    data = xgb.DMatrix(x.reshape(-1, NCOL), nthread=5)
    return np.stack([m.predict(data).reshape(x.shape[:2]) for m in nets], axis=-1)


if __name__ == "__main__":
    train()
