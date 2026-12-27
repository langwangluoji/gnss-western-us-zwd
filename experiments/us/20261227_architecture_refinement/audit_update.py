"""Check local training and compare the t-1 prior with and without reference queries."""
import hashlib
from replay import HERE, DEST, inputs, read, sha, t, np, N, SEEDS
from direction import collect
from score_update import panels, build
from domain import dump


@t.inference_mode()
def run():
    lock = DEST / "lock_C.json"
    spec = read(lock)
    assert spec["core"] == hashlib.sha256(collect()).hexdigest()
    assert spec["replay"] == sha(DEST / "replay.json")
    assert all(sha(HERE / f)==h for f,h in spec["code"].items())
    replay = read(DEST / "replay.json")
    assert inputs() == replay["inputs"]
    frozen = read(HERE / "mean_freeze.json")
    assert all(sha(HERE / k)==h for k,h in frozen["checks"].items())
    out = HERE / "results_C"
    train = read(out / "training.json")
    assert train["lock"] == spec
    curves, differences = {}, []
    t.backends.cuda.matmul.allow_tf32 = True
    for seed,entry in zip(SEEDS,train["members"],strict=True):
        member = frozen["members"][str(seed)]
        assert member["sha256"] == sha(HERE.parents[2] / member["path"])
        folder = DEST / f"increment_{seed}"
        assert read(folder / "receipt.json")==entry
        assert entry["seed"]==seed and entry["steps"]==N and entry["lock"]==sha(lock)
        assert entry["weights"]==sha(folder / "final.pt")
        path = folder / "curve.json"
        series = read(path)
        assert [r["step"] for r in series]==list(range(1000,26001,1000))
        assert all(np.isfinite([r["loss"], *r["score"]]).all() for r in series)
        assert entry["monitor_0_5"]==series[-1]["score"] and entry["pilot_0_5"]==series[0]["score"]
        if seed==17:
            assert series[0]["score"][0] <= entry["reference_0_seed17"] + 2
        curves[str(seed)] = sha(path)
        full = build("111", seed)
        for layout,ts,x,g,q,_ in panels():
            g,q = [t.as_tensor(a,device="cuda",dtype=t.float32).expand(6,-1,-1) for a in (g,q)]
            active = t.ones(g.shape[:2], dtype=t.bool, device="cuda")
            vals = []
            for tick, windows in zip(ts.reshape(-1,6),np.split(x,30),strict=True):
                history = t.as_tensor(windows,device="cuda",dtype=t.float32)
                old = t.cat([t.full_like(history[..., :1],t.nan), history[..., :-1]],-1)
                hour = t.as_tensor(tick,device="cuda")-1
                one = full(old,g,q,active,hour)[0][...,1:]
                both = full(old,g,t.cat([q,g],1),active,hour)[0][:,:q.shape[1],1:]
                vals.append((one-both)*45)
            delta = t.cat(vals)
            assert delta.isfinite().all()
            row = dict(seed=seed,layout=layout,max_mm=delta.abs().max().item(),
                       rms_mm=delta.square().mean().sqrt().item())
            print(row,flush=True)
            differences.append(row)
    dump(out/"audit.json",dict(lock=sha(lock),training=sha(out/"training.json"),
         curves=curves, prior_query_batching=differences, program=sha(HERE/"audit_update.py")))


if __name__=="__main__":
    run()
