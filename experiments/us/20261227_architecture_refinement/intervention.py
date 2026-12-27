"""Frozen member dependence. Never used by the selection rule."""
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch as t
import direction
from validate_field import build
from holes import panels, masks, available
from scores import HERE, WORK, direct, SEEDS, digest, dump, table


def self_term(xy, weight):
    unit = t.nn.functional.normalize(xy, dim=-1, eps=1e-6)
    return -weight * unit.square().sum(-1).unsqueeze(-2)


def off(logits, *args):
    return logits


def intact(net, values):
    ts, x, g, q, owner, ok = values
    # No hole pass: predict only the intact part with the very same batch size.
    args = tuple(t.as_tensor(z, device="cuda", dtype=t.float32) for z in (x, g, q))
    out = []
    for h, subset in zip(np.split(ts, 8), args[0].split(6)):
        p = net(subset, args[1].expand(6, -1, -1), args[2].expand(6, -1, -1),
                t.ones_like(subset[..., 0], dtype=t.bool), t.as_tensor(h, device="cuda"))
        out.append((45 * p[0] + 80).cpu().numpy())
    return np.where(ok[owner].T[..., None], np.concatenate(out), np.nan)


def run():
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32 = True
    rows = []
    inputs = {}
    for layout, ts, x, g, q, groups, y in panels():
        _, owner, active = masks(g, q, groups)
        values = ts, x, g, q, owner, available(x, active)
        for tag in [*direction.ARMS, "local_delta", "local_plain"]:
            for seed in SEEDS:
                net = build(tag, seed)
                key = f"{tag}_{seed}"
                path = WORK / "holes" / key / f"{layout}.npz"
                with np.load(path) as f:
                    ref = f["pred"][0]
                inputs[key] = digest(WORK / key / "final.pt")
                with t.no_grad():
                    np.testing.assert_array_equal(ref, intact(net, values))
                    if tag in direction.ARMS:
                        with patch.object(net, "adjust", off):
                            cases = {"off": intact(net, values)}
                        if tag != "range_control":
                            with patch.object(direction, "alignment", self_term):
                                cases["prior_only"] = intact(net, values)
                    else:
                        net.gate_local.zero_()
                        cases = {"off": intact(net, values)}
                for case, pred in cases.items():
                    err = np.stack([ref, pred]).astype(float) - y[None]
                    change = np.diff(direct(err), axis=0)[0]
                    movement = np.sqrt(np.nanmean(np.diff(err[..., 0], axis=0)**2))
                    rows.append(dict(model=tag, case=case, seed=seed, layout=layout,
                                     now=change[0], future=change[-1], movement=movement))
                del net
    df = pd.DataFrame(rows)
    print(df.groupby(["model", "case"])[["now", "future", "movement"]].mean())
    table(HERE / "intervention.csv", df)
    dump(HERE / "intervention_checks.json", dict(
        program=digest(__file__), plan=digest(HERE / "intervention.json"), weights=inputs,
        exact_intact=30, gpu=t.cuda.get_device_name(), torch=str(t.__version__)))


if __name__ == "__main__":
    run()
