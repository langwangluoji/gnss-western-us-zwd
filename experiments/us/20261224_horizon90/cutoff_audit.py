"""Reproduce stored hindcasts from physically truncated reference histories."""

import json
import numpy as np
import pandas as pd
import torch
from attention import models
from compare import windows
from competitors import outputs
from daily import HERE, OUT, T0
from forecast import Model, reference_data, reduced_sets
from memory_response import inputs_at, unconstrained
from separation import climatology, compose, contenders, slow_response, fast_linear
from filters import direct
from neural import H, forward, Response
from replica import load as replica, PATH as REPLICA
from forecast import FAST
from terrain_cycle import compose_calendar
from spec import Case, YEARS
from state import state
from tree import load_trees


def main():
    torch.set_num_threads(3)
    model = Model()
    torch.backends.cuda.matmul.allow_tf32 = False
    att = models("cuda")
    trees = load_trees()
    st = replica()
    nets = []
    for b in json.loads((HERE / "replica_archive.json").read_bytes())["weights"]:
        net = Response(FAST, st, 48)
        net.load_state_dict(
            torch.load(
                REPLICA / f"replica_{b['seed']}.pt",
                map_location="cpu",
                weights_only=True,
            )
        )
        nets.append(net.eval())
    use = json.loads((HERE / "terrain_selection.json").read_bytes())["fit"]
    gamma = contenders((st["sa"], st["sb"], int(st["n"])))["month"]
    rows = []
    for yr in YEARS:
        for region in ("original", "additional", "balloon"):
            c = Case(region, yr)
            z, h, r, q, o = reference_data(c)
            meta = c.info()
            ix = np.unique(np.linspace(0, len(q) - 1, min(len(q), 19), dtype=int))
            qs = q.iloc[ix].reset_index(drop=True)
            ii = [0, 58 + (yr == 2024), 133, 274]
            if c.full:
                ii.append(len(o) - 1)
            if region != "original":
                ii = [ii[2]]
            for i in ii:
                end = o[i] + 1
                z0, h0 = z[:end].copy(), h[:end].copy()

                def build(keep):
                    ref = r[keep].reset_index(drop=True)
                    f = state(
                        z0[:, keep],
                        h0[:, keep],
                        ref,
                        qs,
                        o[i : i + 1],
                        o[0],
                        extras=region == "original",
                    )
                    f.update(climatology(f, z0[: o[0], keep], ref, qs))
                    return f

                f = build(np.ones(len(r), bool))
                assert len(z0) == len(h0) == int(f["orig"][0]) + 1
                assert not set(f["refs"]).intersection(q.station)

                def compare(name, values, group="forecasts"):
                    p = np.load(
                        OUT / group / c.path.name / (name + ".npy"), mmap_mode="r"
                    )
                    obs = p[i, ix, :]
                    error = np.abs(values[0] - obs)
                    result = dict(
                        year=yr,
                        issue=str((T0 + pd.Timedelta(days=int(o[i]))).date()),
                        region=region,
                        group=group,
                        model=name,
                        positions=len(ix),
                        leads=90,
                        max_mm=error.max(),
                        mean_mm=error.mean(),
                    )
                    assert np.isfinite(error).all() and error.max() < 0.005, result
                    rows.append(result)

                for name, y in model.results(f, z0, h0, r, qs, c.methods, 2022):
                    compare(name, y)
                for name, take in reduced_sets(c, meta, r, q):
                    g = build(take)
                    compare(name, model.core(g))
                    if name == "hole":
                        compare("hole_season", windows(g["season"]))
                cal, _ = compose_calendar(z0, r, qs, f["orig"], o[0])
                t = {**f, "season": cal[use]}
                compare("terrain", windows(t["season"]), "refined")
                compare("fixed_mix", windows(cal["stack"]), "refined")
                compare("terrain_fast", compose(t, model.response(t), 0.0), "refined")
                x = inputs_at(t, z0, r, qs)
                with np.load(OUT / "terrain_cycle/response.npz") as g:
                    compare("free", unconstrained(t, x, g["free"]), "refined")
                if not c.soundings:
                    p = fast_linear(f, direct(st, end=1))
                    slow = slow_response(f, gamma)
                    compare(
                        "ngl_ridge",
                        np.maximum(
                            0,
                            windows(f["mu"])
                            + windows(f["scale"]) * fast_linear(f, direct(st)),
                        ),
                        "replica",
                    )
                    compare("ngl_linear", compose(f, p, slow), "replica")
                    if nets:
                        p[..., :H] = np.mean([forward(f, net) for net in nets], axis=0)
                        compare("ngl_split", compose(f, p, slow), "replica")
                    for k, a in outputs(f, trees, att).items():
                        if k in ("tree", "attention"):
                            compare(k, a, "competitors")
                print(
                    yr, region, i, len(rows), max(x["max_mm"] for x in rows), flush=True
                )
    s = pd.DataFrame(rows)
    s.to_csv(HERE / "cutoff_audit.csv", index=False, float_format="%.10f")
    print(s.groupby("group").max_mm.agg(["size", "max"]).to_string(), flush=True)


if __name__ == "__main__":
    main()
