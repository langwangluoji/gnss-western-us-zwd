"""Frozen CPU response to zero and reversed innovations. No held-site reader."""

import argparse
from time import monotonic

import numpy as np
import torch

import condition_scores
import condition_issue as net
import thinning
from conditioning import INDEX as PARENT, MODES, SCALE, layout
from domain import HERE, STORE, WORK, digest, inputs, read, dump
from snapshot import PLAN, describe_reports, path, reports


def one(model, raw, ix, first, nxt, record):
    name, seed = record["layout"], record["seed"]
    fn = condition_scores.path(name, seed)
    assert record["file"] == digest(fn)
    n = len(raw["q"])
    a = condition_scores.load(name, seed)[:, :, : len(ix)]
    p, s, _, _ = net.forward(model, raw, ix, first, nxt, "prior")
    assert p.shape == (len(ix), n + len(nxt), 7)
    err = max(
        abs(p[:, :n] - a[0, 0]).max(),
        abs(s[:, :n] * SCALE - a[0, 1]).max(),
    )
    if err > 0.001:
        raise RuntimeError("Inconsistent sparse replay")
    j = MODES.index("current")
    actual, spread = net.forward(model, raw, ix, first, nxt, "current")
    np.testing.assert_array_equal(actual, a[j, 0])
    np.testing.assert_array_equal(spread * SCALE, a[j, 1])
    rows = raw["ts"][ix] - raw["start"]
    assert len(np.unique(rows)) == len(rows)
    now = np.ix_(rows, nxt)
    values = raw["z"][now]
    base = p[:, n:, 0]
    # The artificial table is only read at the current hour at these
    # candidates. history(..., "current") cannot expose an earlier change.
    centre, reverse = reports(values, base)
    probe = dict(raw, z=raw["z"].copy())
    valid = np.isfinite(values)
    assert np.array_equal(valid, np.isfinite(centre))
    assert np.array_equal(valid, np.isfinite(reverse))
    symmetry = abs(
        values[valid].astype(float) + reverse[valid] - 2.0 * base[valid].astype(float)
    ).max()
    assert symmetry < 1.0e-4
    info = dict(sparse_difference=float(err), reflection_difference=float(symmetry))
    out = {}
    for key, extra in (("centre", centre), ("reverse", reverse)):
        probe["z"][now] = extra
        m, sd = net.forward(model, probe, ix, first, nxt, "current")
        out[key] = m
        out[key + "_sd"] = sd
        info[key] = describe_reports(extra)
    np.testing.assert_array_equal(values, raw["z"][now])
    return dict(out, ix=ix, first=first, nxt=nxt, b=base), info


def main(seeds, smoke):
    thinning.open_plan()
    thinning.check()
    raw = inputs()
    records = {(r["layout"], r["seed"]): r for r in read(PARENT)["runs"]}
    for seed in seeds:
        model, weights = net.load("continued", seed, "cpu")
        for name, ix, first, nxt in layout(raw):
            old = records[name, seed]
            assert old["weights"] == weights
            f = path(name, seed)
            receipt = f.with_suffix(".json")
            extra = {
                s: digest(HERE / s)
                for s in (
                    "snapshot.py",
                    "snapshot_issue.py",
                    "condition_issue.py",
                    "condition_scores.py",
                    "conditioning.py",
                    "predict.py",
                    "thinning.py",
                )
            }
            base = dict(
                parent=digest(PARENT),
                source_packet=old["file"],
                seed=seed,
                layout=name,
                weights=weights,
                rule=digest(PLAN),
                sources=extra,
                reference=digest(STORE / "references.npz"),
                backend="cpu",
                torch=str(torch.__version__),
                batch=net.BS,
                core=digest(WORK / "core/wet_field.py"),
            )
            if not smoke and receipt.is_file():
                prior = read(receipt)
                assert all(prior[k] == v for k, v in base.items())
                assert prior["file"] == digest(f)
                continue
            t = monotonic()
            out, info = one(model, raw, ix[:12] if smoke else ix, first, nxt, old)
            print(name, seed, info, round(monotonic() - t, 2), flush=True)
            if smoke:
                return
            sha = thinning.arrays(f, **out)
            dump(receipt, dict(base, diagnostics=info, file=sha))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seeds", type=int, choices=thinning.SEEDS, nargs="+", default=thinning.SEEDS
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    main(args.seeds, args.smoke)
