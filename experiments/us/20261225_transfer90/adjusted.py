"""Secondary time-scale calibration. Issue all variants, including the rejected tails."""

import argparse
import time

import numpy as np
import pandas as pd
import torch
from transfer_setup import REGIONS, YEARS, HERE, sha
from casework import frames, network, prepare, Save, complete, report
from memory_estimate import read, source
from time_response import NEAR, LATE, DECIDED, decision, build_input, exposure, predict
from second_paths import code, feature_graph, norm_preds, absolute
from refit import selection, SEEDS
from fit_responses import configure, load, END
from neural import features
from verification import save_table


def versions():
    return dict(
        **code(),
        **source(),
        adjust=sha(HERE / "adjusted.py"),
        rules=sha(DECIDED),
        gain=sha(HERE / "time_response.py"),
        archive=sha(HERE / "memory_transfer.csv"),
    )


def forecast_names():
    return ["time_" + k for k in NEAR] + ["tail_" + k for k in LATE if k != "zero"]


def names(d):
    return "time_" + d["near"]["selected"], "tail_" + d["late"]["selected"] if d[
        "late"
    ]["selected"] != "zero" else "time_" + d["near"]["selected"]


def correction(f, near, meta):
    return build_input(
        {
            "season": f["season"],
            "scale": f["scale"],
            "features": features(f),
            "origins": f["orig"],
        },
        near,
        meta,
    )


def predicted(a, d):
    for tag in NEAR:
        yield "time_" + tag, predict(a, tag, "zero", d["coef"])[..., :7]
    for tag in LATE:
        if tag != "zero":
            yield "tail_" + tag, predict(a, d["near"]["selected"], tag, d["coef"])


def issue(c, d, version):
    if complete(c, "timing", version):
        print(c.path.name, "verified", flush=True)
        return
    t = time.monotonic()
    f = prepare(network(c))
    mem = read(c.region, c.year, c.name, f["stations"])
    near = np.asarray(c.read("near_location"))
    data = correction(f, near, mem)
    out = Save(c, "timing", version)
    for name, result in predicted(data, d):
        if name == "time_raw":
            np.testing.assert_allclose(result, near, rtol=0.0, atol=0.0001)
        out.write(name + ".npy", result)
    detail = {
        "w_" + k: exposure(data, k, d["coef"]).astype("f4")
        for k in ["lead", "lag", "context"]
    }
    detail.update(lags=mem["seasonal"], rho=mem["annual"], years=mem["years"])
    out.write("gains.npz", detail)
    assert version == versions()
    out.commit(methods=forecast_names(), retained=list(names(d)))
    print(c.path.name, round(time.monotonic() - t, 2), flush=True)


def audit(c, d, ensemble):
    # The proxy covariances use only pre-year observations. Check a subset from scratch.
    from adaptive_memory import maps

    rng = np.random.default_rng(20261225 + c.year + len(c.query()))
    ids = np.sort(rng.choice(len(c.query()), min(6, len(c.query())), replace=False))
    allmem = read(c.region, c.year, c.name, c.query().station.values)
    rows = []
    for i in (0, 120, len(c.orig) - 1):
        inputs = network(c, i, ids)
        f = prepare(inputs)
        z, h, r, q, o, cut = inputs
        if i == 0:
            mem = maps(z[:cut], r, q, cut)
            np.testing.assert_allclose(
                mem["annual"], allmem["annual"][ids], atol=1.0e-5
            )
        x, g = feature_graph(inputs, f, "cpu")
        near = absolute(
            f, np.mean(norm_preds("near_location", ensemble, x, g), axis=0, dtype="f4")
        )
        a = correction(f, near, mem)
        for name, v in predicted(a, d):
            err = np.abs(c.read(name)[i, ids] - v[0])
            assert np.isfinite(err).all() and err.max() < 0.005, (c, i, name, err.max())
            rows.append(
                dict(
                    panel=c.key,
                    year=c.year,
                    issue=i,
                    model=name,
                    values=err.size,
                    max_mm=err.max(),
                    mean_mm=err.mean(),
                )
            )
    print(c.path.name, max(v["max_mm"] for v in rows), flush=True)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["issue", "audit"])
    p.add_argument("--regions", nargs="+", choices=REGIONS, default=REGIONS)
    p.add_argument("--years", nargs="+", type=int, choices=YEARS, default=YEARS)
    a = p.parse_args()
    d = decision()
    assert (
        selection()["near"] == ["pooled", "location"]
        and selection()["cycle"] == "season"
    )
    torch.set_num_threads(3)
    configure(42)
    ens = [load("pooled", END, "location", k) for k in SEEDS]
    version = versions()
    out = []
    for c in frames(a.regions, years=a.years):
        if a.step == "issue":
            issue(c, d, version)
        else:
            out += audit(c, d, ens)
    if tuple(a.regions) == REGIONS and tuple(a.years) == YEARS:
        if a.step == "audit":
            save_table(pd.DataFrame(out), "timing_cutoff", HERE)
        else:
            report("timing", version)


if __name__ == "__main__":
    main()
