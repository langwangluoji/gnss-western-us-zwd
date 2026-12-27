"""After training: replay matched checkpoints, freeze inputs and mask neighborhoods."""
import argparse
import numpy as np
import pandas as pd
import torch as t
from background_models import (ARMS, ARCH, PREVIOUS, HERE, WORK, make, Calendar,
                               calendar_data, digest, dump, read, table)
from score_inputs import records
import holes
import scores
from reuse import original


class Neutral:
    """A constant 80 mm maps to a zero feature and removes climatological structure."""
    def __init__(self, cal, mode):
        assert mode in ("reference", "query", "both")
        self.cal, self.mode = cal, mode

    def __call__(self, geo, time):
        v = self.cal(geo, time)
        role = "query" if time.shape[-1] == 7 else "reference"
        return t.where(v.isfinite(), 80., v) if self.mode in ("both",role) else v


def build(tag, seed, cal):
    if tag == "111":
        path = WORK.parent / "field_learning/fit" / f"111_{seed}" / "final.pt"
        sha = read(ARCH / "mean_freeze.json")["members"][str(seed)]["sha256"]
        model = original.Experiment("111")
    else:
        path = WORK / f"{tag}_{seed}/final.pt"
        sha = read(HERE / f"training_{tag}.json")[str(seed)]["weights"]
        model = make(tag, cal)
    assert digest(path) == sha
    model.load_state_dict(t.load(path, map_location="cpu", weights_only=True))
    return model.cuda().eval()


def sensitivity(cal):
    from replay import j, inputs, orig, tr
    assert inputs() == read(ARCH / "replay.json")["inputs"]
    ts, _, y, layouts = scores.dev_data()
    np.testing.assert_array_equal(orig, ts)
    np.testing.assert_array_equal(tr.layouts, layouts)
    full = j.obs.layouts
    selected = [i for i,k in enumerate(layouts) if k.endswith("_0.2")]
    assert len(selected) == 3
    matched, rows = {}, []
    for tag in ARMS:
        for seed in scores.SEEDS:
            model = build(tag, seed, cal)
            expected, sha = scores.errors(tag, seed, ts, layouts, np.isfinite(y))
            np.testing.assert_array_equal(j.obs.evaluate(model, full=True), expected)
            matched[f"{tag}_{seed}"] = sha
            print("Exact nine-layout replay", tag, seed, flush=True)
            parent = expected[selected]
            try:
                j.obs.layouts = [layouts[k] for k in selected]
                for mode in (("both","reference","query") if tag == "feature" else ("both",)):
                    model.calendar = Neutral(cal, mode)
                    changed = j.obs.evaluate(model, full=True)
                    np.testing.assert_array_equal(np.isfinite(changed), np.isfinite(parent))
                    assert not np.isinf(changed).any()
                    delta = changed.astype(float) - parent
                    for layout, v, u, d in zip(j.obs.layouts, scores.direct(changed),
                                               scores.direct(parent), delta, strict=True):
                        rows.append(dict(model=tag, neutral=mode, seed=seed, layout=layout,
                                         **dict(zip(scores.ENDPOINTS,v)),
                                         delta_now=v[0]-u[0], delta_future=v[-1]-u[-1],
                                         rms_shift_now=np.sqrt(np.nanmean(d[...,0]**2))))
                    print("Neutral",tag,seed,mode,np.mean(scores.direct(changed)[:,0]),flush=True)
            finally:
                j.obs.layouts = full
            del model
    frame = pd.DataFrame(rows)
    means = frame.groupby(["model","neutral"])[scores.ENDPOINTS +
                  ["delta_now","delta_future","rms_shift_now"]].mean().reset_index()
    table(HERE / "neutral.csv",frame)
    table(HERE / "neutral_means.csv",means)
    dump(HERE / "replay_inputs.json",dict(program=digest(__file__), exact=matched,
        plan=digest(HERE/"diagnostics_plan.json"), lock=digest(HERE/"lock.json"),
        task="All nine layouts reproduced exactly. Neutral 80 mm at 182 references. "
             "Deltas are intervention minus the matching trained model, mm."))


def mask_panel(cal):
    folder = HERE / "holes"
    holes.WORK, holes.HERE = WORK, HERE
    holes.run(["111", *ARMS], folder, lambda tag,seed:build(tag,seed,cal))
    assert digest(folder/"hole_support.csv") == digest(PREVIOUS/"holes/hole_support.csv")
    def control(folder):
        df = pd.read_csv(folder/"hole_members.csv",dtype={"model":str})
        return df.query("model=='111'").set_index(["seed","layout","mask"]).sort_index()
    pd.testing.assert_frame_equal(control(folder),control(PREVIOUS/"holes"),check_exact=True)


def intervals():
    folder = HERE / "holes"
    meta = read(folder/"holes.json")
    assert meta["skipped"] == 0 and meta["program"] == digest(ARCH / "holes.py")
    rows = pd.read_csv(folder/"hole_members.csv",dtype={"model":str})
    panel, hashes = {k:[] for k in ("111", *ARMS)}, {}
    for layout, ts, x, g, q, groups, y in holes.panels():
        key = holes.fingerprint(ts,x,g,q,groups,y)
        assert key == meta["inputs"][layout]
        order = ts.argsort()
        blocks = scores.Blocks(ts[order],q)
        engine = scores.Macro(blocks,np.isfinite(y[order]),1)
        for tag in panel:
            for seed in scores.SEEDS:
                name = f"{tag}_{seed}"
                path = WORK / "holes" / name / f"{layout}.npz"
                hashes[f"{name}/{layout}"] = digest(path)
                with np.load(path) as a:
                    assert str(a["key"]) == meta["program"] + key + meta["inputs"][name]
                    err = a["pred"][1].astype(float) - y
                v = engine.evaluate(err[order])[:,0,0,0]
                row = rows.query("model==@tag and layout==@layout and seed==@seed and mask=='hole'")
                np.testing.assert_allclose(v[0],row.now.item(),atol=1e-9,rtol=0)
                panel[tag].append(v)
    assert all(len(v)==6 for v in panel.values())
    means = {k:np.mean(v,axis=0) for k,v in panel.items()}
    diff = {k+"-111":means[k] - means["111"] for k in ARMS}
    ci = scores.stats(diff,simultaneous=list(diff))
    table(folder/"intervals.csv",ci)
    dump(folder/"intervals.json",dict(blocks=blocks.records(), predictions=hashes,
        program=digest(__file__), rule="0 h, masked inputs, two secondary contrasts against 111."))
    print(ci.to_string(index=False))


def latency(raw):
    from validate_field import cost
    if (HERE / "latency.csv").exists():
        return
    layout, ts, x, g, q, _, _ = next(holes.panels())
    args = tuple(t.as_tensor(v, device="cuda") for v in (
        x[:1].astype("f"), g[None].astype("f"), q[None].astype("f"),
        np.ones((1, len(g)), bool), ts[:1].astype("i8")))
    rows = []
    tags = ["111", *ARMS]
    for seed, order in ((17,tags),(42,tags[::-1])):
        for tag in order:
            net = build(tag, seed, None if tag == "111" else Calendar(*raw,"cuda"))
            rows.append(dict(model=tag,seed=seed,layout=layout,issue=ts[0],**cost(net,args)))
            del net
            t.cuda.empty_cache()
    table(HERE / "latency.csv",pd.DataFrame(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["sensitivity","holes","latency"])
    stage = parser.parse_args().stage
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32 = True
    scores.WORK = WORK
    records()
    assert t.cuda.get_device_name() == read(HERE/"lock.json")["gpu"]
    raw = calendar_data()
    if stage == "latency":
        latency(raw)
    elif stage == "holes":
        mask_panel(Calendar(*raw,"cuda"))
        intervals()
    else:
        sensitivity(Calendar(*raw,"cuda"))
