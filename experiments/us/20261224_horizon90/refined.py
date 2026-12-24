"""Reference-only terrain calendars, and a separate free lead-response check."""

import json

import numpy as np
import torch
from compare import windows
from daily import HERE, OUT, dump, sha
from forecast import Model, reference_data, setup
from memory_response import CACHE, inputs_at, policy, unconstrained
from separation import compose
from spec import cases
from terrain_cycle import compose_calendar

PATH = OUT / "refined"
GROUPS = ("original", "additional", "balloon")


def produce(z, h, r, q, orig, model, response, selection):
    f = setup(z, h, r, q, orig)
    assert "labels" not in f
    climatologies, _ = compose_calendar(z, r, q, orig, orig[0])
    x = inputs_at(f, z, r, q)
    assert policy() == selection["calendar"]
    fast = model.response(f)
    out = {"fixed_mix": windows(climatologies["stack"])}
    f["season"] = climatologies[selection["calendar"]]
    out["terrain"] = windows(f["season"])
    out["terrain_fast"] = compose(f, fast, 0.0)
    out["free"] = unconstrained(f, x, response["free"])
    if selection["selected"] is not None:
        out["terrain_memory"] = compose(f, fast, x @ response["memory"])
    return out, climatologies["aligned"]


def main():
    torch.set_num_threads(3)
    model = Model()
    selection = json.loads((HERE / "memory_selection.json").read_bytes())
    assert selection["source"] == sha(HERE / "memory_response.py")
    assert sha(CACHE / "response.npz") == selection["weights"]
    with np.load(CACHE / "response.npz") as v:
        response = dict(v)
    rows = []
    for case in cases(GROUPS):
        data = reference_data(case)
        out, s = produce(*data, model, response, selection)
        np.testing.assert_allclose(case.read("aligned"), windows(s), atol=2.0e-5)
        np.testing.assert_allclose(
            case.read("fast_only")[..., :3], out["terrain_fast"][..., :3], atol=2.0e-5
        )
        dest = PATH / case.path.name
        dest.mkdir(parents=True, exist_ok=True)
        for name, v in out.items():
            assert (
                v.shape == case.read("season").shape
                and np.isfinite(v).all()
                and v.min() >= 0
            )
            path = dest / (name + ".npy")
            np.save(path, np.ascontiguousarray(v, dtype="f4"))
            rows.append(dict(case=dest.name, name=name, sha256=sha(path)))
        print(case.path.name, list(out), flush=True)
    dump(
        dict(selection=sha(HERE / "memory_selection.json"), files=rows),
        HERE / "refined_archive.json",
    )


if __name__ == "__main__":
    main()
