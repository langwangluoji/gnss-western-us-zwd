"""Refit a fixed set of controls after time-ordered, pre-2017 screening."""

import argparse
import gc
import json

import torch
from transfer_setup import HERE, dump, sha
from responses import SHORT, GRUS
from fit_responses import Samples, PROTOCOLS, END, fit, report, path

SEEDS = (17, 42, 73)
DECISION = HERE / "carry_selection.json"


def selection():
    d = json.loads(DECISION.read_bytes())
    assert d["years"] == [2013, 2014, 2015, 2016]
    assert d["near"][1] in SHORT and d["long"][1] in GRUS
    assert d["selected"] == (d["acceptable"][0] if d["acceptable"] else "early")
    return d


def other(name):
    assert name in PROTOCOLS
    return next(k for k in PROTOCOLS if k != name)


def names(d):
    near, winning = d["near"]
    long, _ = d["long"]
    return {
        **{"near_" + k: (near, k) for k in SHORT},
        "near_other": (other(near), winning),
        **{"long_" + k: (long, k) for k in GRUS},
        "long_other": (other(long), "gru"),
    }


def schedule(d):
    order = {}
    for protocol, items in PROTOCOLS.items():
        cols = [k for p, k in names(d).values() if p == protocol]
        assert len(cols) == len(set(cols)) and cols
        order[protocol] = cols
    return order


def run(device):
    from fit_responses import fingerprint

    d = selection()
    work = schedule(d)
    status = dict(
        choice=sha(DECISION),
        schedule=work,
        seeds=list(SEEDS),
        train_through=END,
        code=fingerprint(),
        names=names(d),
    )
    print(status, flush=True)
    dump(status, HERE / "refit_schedule.json")
    for prot, arms in work.items():
        data = Samples(prot, END, device)
        for seed in SEEDS:
            for kind in arms:
                fit(data, kind, seed)
        del data
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        report()
    for p, k in names(d).values():
        for s in SEEDS:
            assert path(p, END, k, s).is_file()
    assert sha(DECISION) == status["choice"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    a = parser.parse_args()
    torch.set_num_threads(3)
    run(a.device)
