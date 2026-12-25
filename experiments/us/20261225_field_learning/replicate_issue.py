"""Issue the remaining crossed means. Reuse, verify and identify baseline packets."""

import argparse
import io
from time import monotonic

import numpy as np
import pandas as pd
import torch as t
from domain import HERE, STORE, read, table, inputs, digest, immutable, dump
from replicate import PLAN, LOCK, LOSS, ARCH, INDEX, group, issued
from replicate_capacity import FILE, active
from replicate_train import fingerprint, initialized
from predict import net, infer


def one(sample, tag, init, sampler, meta, small=False):
    src = group(tag, init, sampler)
    info = read(src / "receipt.json")
    assert info["arm"] == tag and info["sampler"] == sampler and info["init"] == init
    assert info["weights"] == digest(src / "final.pt")
    assert info["lock"] == digest(LOCK)
    t.manual_seed(init)
    model = initialized(tag, init, net.Experiment, net.AttentionField)
    assert (
        fingerprint(model)
        == info["initial"]
        == meta["initial"][str(init)]["attention" if tag == "attention" else "graph"]
    )
    model.load_state_dict(
        t.load(src / "final.pt", map_location="cpu", weights_only=True)
    )
    # In the objective-only variants, use the unmodified predictor and check
    # that removing the penalty hook does not alter the predicted values.
    if tag in LOSS:
        plain = net.Experiment("111")
        plain.load_state_dict(model.state_dict())
        if small:
            short = dict(sample, ts=sample["ts"][:6])
            p0 = infer(model.eval(), tag, short, device="cpu")[0]
            p1 = infer(plain.eval(), "111", short, device="cpu")[0]
            np.testing.assert_array_equal(p0, p1)
        model = plain
    role = "attention" if tag == "attention" else tag if tag in ARCH else "111"
    path = issued(tag, init, sampler)
    if not path.exists():
        p = infer(model.eval().cuda(), role, sample)[0]
        assert (
            p.shape == (len(sample["ts"]), len(sample["q"]), 7) and np.isfinite(p).all()
        )
        buf = io.BytesIO()
        np.savez(buf, p=p, ts=sample["ts"], names=sample["names"])
        immutable(path, buf.getvalue())
    with np.load(path) as data:
        np.testing.assert_array_equal(data["ts"], sample["ts"])
        np.testing.assert_array_equal(data["names"], sample["names"])
        assert np.isfinite(data["p"]).all()
    rec = dict(
        model=tag,
        init=init,
        order=sampler,
        initial=info["initial"],
        receipt=digest(src / "receipt.json"),
        weights=info["weights"],
        dev=info["dev"],
        values=digest(path),
        lock=digest(LOCK),
        design=digest(PLAN),
        allocation=digest(FILE),
        issuance=digest(__file__),
        input=digest(STORE / "references.npz"),
        predict=digest(HERE / "predict.py"),
    )
    dump(path.with_suffix(".json"), rec)
    return rec


def issue(only_ready=False):
    if (HERE / "evaluation_seal.json").exists() or (STORE / "verification").exists():
        raise RuntimeError("Completed blind predictions cannot be updated.")
    sample = inputs()
    meta = read(LOCK)
    rows = []
    panel = active()
    for tag, init, sampler in panel.jobs:
        if only_ready and not (group(tag, init, sampler) / "receipt.json").is_file():
            continue
        tic = monotonic()
        rec = one(sample, tag, init, sampler, meta, tag in LOSS and sampler == 17)
        print(tag, init, sampler, round(monotonic() - tic, 2), flush=True)
        rows.append(rec)
        t.cuda.empty_cache()
    if not only_ready:
        assert len(rows) == panel.count
        table(INDEX, pd.DataFrame(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--available", action="store_true")
    issue(p.parse_args().available)
