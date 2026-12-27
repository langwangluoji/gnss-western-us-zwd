"""Use the historical 26k training routine with an independent artifact root."""
from climate import (HERE, OUT, ARCH, Calendar, Seasonal, prepare, GRID_SHA256,
                     digest, dump, core_sha256, read, np, t)
from fit import run_one, safety, curve
from replay import tr, inputs, OLD, SEEDS, N, plan_hash
import hashlib
import shutil
import argparse


def main(pilot_only):
    history=read(ARCH/"replay.json")
    assert history["inputs"]==inputs()
    assert history["script"]==digest(ARCH/"replay.py")
    assert history["gpu"]==t.cuda.get_device_name() and history["torch"]==str(t.__version__)
    raw=prepare()
    cal=Calendar(*raw,"cuda")
    def factory(name):
        assert name=="gpt3"
        return Seasonal(cal)

    checks=safety(factory,"gpt3")
    print("Initial",checks,flush=True)
    assert checks["init_max_mm"]==0 and checks["extra"]==1 and checks["extra_grad_l1"]>0
    plans={s:tr.schedule(s,N) for s in SEEDS}
    schedule={str(s):plan_hash(plan) for s,plan in plans.items()}
    assert schedule=={str(c["seed"]):c["schedule"] for c in history["controls"] if c["exact"]}
    sources=[HERE/k for k in ("climate.py","design.json","fit_seasonal.py","test_climate.py")]
    sources.extend([ARCH/k for k in ("fit.py","replay.py","replay.json","scores.py","holes.py")])
    sources.append(HERE.parent/"20261227_zwd_baselines/gpt3_baseline.py")
    lock=dict(sources={str(k.relative_to(HERE.parent).as_posix()):digest(k) for k in sources},
              gpu=history["gpu"],torch=history["torch"],core=core_sha256,grid=GRID_SHA256,
              climate=hashlib.sha256(raw[1].tobytes()).hexdigest(),schedule=schedule,
              zero=checks["init_max_mm"],parameters=checks["parameters"],updates=N)
    dump(OUT/"lock.json",lock)
    dump(HERE/"lock.json",lock)
    key=digest(OUT/"lock.json")
    tr.Memory=factory
    pilot=OUT/"pilot"
    pilot.mkdir(exist_ok=True)
    short=run_one(pilot,"gpt3",17,[x[:1000] for x in plans[17]],key)
    reference=curve(OLD/"111_17")[0]
    assert reference["step"]==1000
    diff=np.subtract(short["monitor"],reference["score"])
    print("pilot minus 111 at 0/6 h",diff,flush=True)
    if not (HERE/"pilot.json").exists():
        dump(HERE/"pilot.json",dict(record=short,grad=checks["extra_grad_l1"],
             difference=diff.tolist(),passed=bool(np.max(diff)<=1)))
    assert read(HERE/"pilot.json")["record"]==short
    if not np.max(diff)<=1:
        raise RuntimeError("Pilot stop")
    if pilot_only:
        return
    records={}
    for seed in SEEDS:
        dest=OUT/f"gpt3_{seed}"
        dest.mkdir(exist_ok=True)
        if seed==17 and not (dest/"last.pt").exists():
            for name in ("log.jsonl","last.pt"):
                shutil.copyfile(pilot/dest.name/name,dest/name)
        rec=run_one(OUT,"gpt3",seed,plans[seed],key)
        assert [r["step"] for r in curve(dest)]==list(range(1000,N+1,1000))
        state=t.load(dest/"final.pt",map_location="cpu",weights_only=True)
        records[dest.name]=dict(rec,alpha=state["strength"].tanh().item())
    dump(HERE/"training.json",records)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--pilot-only",action="store_true")
    main(p.parse_args().pilot_only)
