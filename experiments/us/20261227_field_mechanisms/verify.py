"""Verify all public evidence in separate interpreters. Does not use local archives."""
import os
from pathlib import Path
import subprocess
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parent


def main():
    env = os.environ.copy()
    for k in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        env[k] = "1"
    env.pop("ZWD_FIELD_CACHE", None)
    for name in ("support", "spatial", "history", "spectrum", "vertical", "updates", "horizon"):
        subprocess.run([sys.executable, "-B", str(ROOT/name/"verify.py")], check=True, env=env)
    x = pd.read_csv(ROOT/"support/precision.csv")
    assert len(x)==48 and not x.duplicated(["panel","layout","seed","model"]).any()
    assert x.largest_lead.max() < 0.001
    assert (x.now.abs()<=x.largest_lead+1e-10).all()
    for panel, cmp in (("mask", ["aligned-random","height-random","hole-near"]),
                       ("bearing", ["balance-nearest","balance-coin"])):
        d = x[x.panel==panel].groupby("model").now.mean()
        effects = pd.read_csv(ROOT/f"support/{panel}_effects.csv").set_index("name")
        for contrast in cmp:
            a,b=contrast.split("-")
            assert abs(d[a]-d[b])<0.001
            effect=effects.loc[contrast,"estimate"]
            assert effect*(effect+d[a]-d[b])>0
    print("Both report-selection panels retain the signs of all five mean changes.")


if __name__=="__main__":
    main()
