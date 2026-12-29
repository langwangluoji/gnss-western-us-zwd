"""Run one local job at a time. Resume by repeating the same command."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ART = ROOT/"artifacts/ground_field_v2/attention_field"


def stamp():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def call(label, filename, *params):
    logfile=ART/(label+".log")
    args=[sys.executable,"-B","-u",str(HERE/filename),*map(str,params)]
    start=time.monotonic()
    entry=dict(label=label,started=stamp(),params=args[4:])
    status=ART/"active.json"
    status.write_text(json.dumps(entry),encoding="utf8")
    print(label,entry["started"],flush=True)
    with logfile.open("a",encoding="utf8") as out:
        print("Run",stamp(),file=out,flush=True)
        r=subprocess.run(args,cwd=ROOT,stdout=out,stderr=subprocess.STDOUT)
    entry.update(returncode=r.returncode,seconds=round(time.monotonic()-start,2),ended=stamp())
    with (ART/"runs.jsonl").open("a",encoding="utf8") as out:
        print(json.dumps(entry),file=out)
    status.write_text(json.dumps(entry),encoding="utf8")
    if r.returncode:
        print(logfile.read_text(encoding="utf8",errors="replace")[-1800:],flush=True)
        raise SystemExit(r.returncode)


def run(stages):
    if "replay" in stages:
        call("real_replay","real_replay.py")
    if "line" in stages:
        call("line_train","line_train.py")
        call("line_scores","line_scores.py")
    if "planar" in stages:
        for model in ("attention","111"):
            for seed in (17,42):
                for version in ("C","D"):
                    call(f"plane_{model}_{version}_{seed}","planar.py","train",
                         "--backbone",model,"--variant",version,"--seed",seed,"--steps",5000)
    if "evaluate" in stages:
        call("plane_report","planar.py","evaluate")
    if "real" in stages:
        call("real_train","real_train.py","train","--arm","all","--steps",26000)
    if "cost" in stages:
        call("real_cost","real_cost.py")
    if "score" in stages:
        call("real_score","score_real.py")
        call("real_verify","score_verify.py")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stages",nargs="+",choices=["line","replay","planar","evaluate","real","cost","score"])
    args=parser.parse_args()
    ART.mkdir(exist_ok=True,parents=True)
    os.environ.update(OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",
                      PYTHONUTF8="1",PYTHONDONTWRITEBYTECODE="1")
    with (ART/"worker.lock").open("ab+") as lock:
        lock.seek(0)
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.stages)
