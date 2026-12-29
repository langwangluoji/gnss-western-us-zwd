"""Batch-one synchronized cost of native and two signed-read variants."""

from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch as t

from transfer import DESIGN, WORK, bind, make_arm
from world import HERE, PRIOR, sha, write_json
from verify_real import inputs
import calibration as cal
import real_cost as bench
import real_models

TAGS = ("base", "U", "S")


def network(r, b, v, s):
    tag = b if v == "base" else f"{b}_{v}"
    net = real_models.make(b, "base") if v == "base" else make_arm(tag)
    path = cal.folder(r, tag, s) / "final.pt"
    net.load_state_dict(t.load(path, map_location="cpu", weights_only=True))
    return net.cuda().eval()


@t.no_grad()
def timing(r, b, s, cases):
    nets = {v: network(r, b, v, s) for v in TAGS}
    times = {v: [] for v in TAGS}
    for i in range(-bench.WARM, len(cases)):
        for v in bench.order(s, i):
            t.cuda.synchronize()
            start = perf_counter()
            mu = nets[v](*cases[i])[0]
            t.cuda.synchronize()
            elapsed = 1000 * (perf_counter() - start)
            if i >= 0:
                times[v].append(elapsed)
            assert t.isfinite(mu).all()
    return times


def main():
    r, _ = bind()
    info, _ = inputs()
    r.verify_replay()
    src = {
        "panel": sha(HERE / "real_results/scores.json"),
        "script": sha(HERE / "cost_motion.py"),
        "plan": sha(HERE / "diagnostic_plan.json"),
        "prior": sha(PRIOR / "real_cost.py"),
    }
    dest = HERE / "real_diagnostics/cost.json"
    raw = WORK / "timings.json"
    if dest.exists():
        saved = r.read(dest)
        assert saved["sources"] == src and saved["timings"] == sha(raw)
        return
    for item in info["receipts"].values():
        assert (
            sha(cal.folder(r, item["arm"], item["seed"]) / "final.pt")
            == item["weights"]
        )
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32 = True
    name, panel = bench.panel(r.j.obs)
    results = []
    with patch.object(bench, "network", network), patch.object(bench, "VARIANTS", TAGS):
        for s in DESIGN["seeds"]:
            for b in DESIGN["models"][:2]:
                for n in bench.QUERIES:
                    args = [(x, g, q[:, :n], m, h) for x, g, q, m, h in panel]
                    times = timing(r, b, s, args)
                    for v in TAGS:
                        code = b if v == "base" else f"{b}_{v}"
                        cost = bench.profile(r, b, v, s, args)
                        row = dict(
                            seed=s,
                            model=code,
                            queries=n,
                            **cost,
                            median_ms=float(np.median(times[v])),
                            p90_ms=float(np.quantile(times[v], 0.9)),
                        )
                        assert len(times[v]) == 48 and min(times[v]) > 0
                        results.append(dict(**row, ms=times[v]))
                        print(row, flush=True)
    assert len(results) == 36
    write_json(raw, results)
    for z in results:
        del z["ms"]
    write_json(
        dest,
        dict(
            sources=src,
            gpu=t.cuda.get_device_name(),
            torch=str(t.__version__),
            timings=sha(raw),
            layout=name,
            origins=len(panel),
            warmup=bench.WARM,
            rows=results,
            scope="Batch size one, synchronized FP32 / TF32 available. CUDA allocation above inputs, operator count covers supported operations only.",
        ),
    )


if __name__ == "__main__":
    main()
