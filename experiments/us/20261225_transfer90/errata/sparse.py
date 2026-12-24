"""Retain available endpoint sensitivities when a panel has no daily or weekly table."""
import inspect
import json
import datetime as dt
from pathlib import Path
import sys
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from transfer_setup import sha,dump
from embargo import require_release
import transfer_scores
from transfer_scores import SAMPLES,SENS,TestPanel,ENDPOINTS,tabulate


def process(c):
    samples = (
        ["pair"]
        if not c.soundings
        else [*SAMPLES, *([*SENS] if c.year <= 2019 else [])]
    )
    out = [[], [], []]
    counts = []
    for sample in samples:
        p = TestPanel(c, sample)
        mask = p.keep()
        counts.append(
            dict(
                panel=c.key,
                year=c.year,
                sample=sample,
                days=p.year_days,
                registered=len(p.names),
                origins=p.n,
                observations=int(p.nobs.sum()),
                any_days=int((p.nobs > 0).sum()),
                eligible=int((p.nobs >= (60 if c.soundings else 180)).sum()),
                sites_d31_90=int(mask[..., ENDPOINTS.index("D31-90")].any(0).sum()),
                records_d31_90=int(mask[..., ENDPOINTS.index("D31-90")].sum()),
            )
        )
        for mode in (
            ["standard", "complete", "any"] if sample == "pair" else ["standard"]
        ):
            if not p.keep(mode=mode).any():
                continue
            for container, arr in zip(out, tabulate(p, mode)):
                container.extend(arr)
    print(c.path.name, counts[0]["eligible"], counts[0]["records_d31_90"], flush=True)
    return [pd.concat(d, ignore_index=True) if d else pd.DataFrame() for d in out], counts


def checked():
    frozen=inspect.getsource(transfer_scores.process)
    changed=inspect.getsource(process)
    assert changed.count(" if d else pd.DataFrame()")==1
    assert changed.replace(" if d else pd.DataFrame()","")==frozen
    return True


def main():
    release=require_release()
    assert checked()
    notice=HERE/"sparse_notice.json"
    assert sha(Path(__file__))==json.loads(notice.read_bytes())["adapter"]
    when=dt.datetime.now(dt.timezone.utc).isoformat()
    original=transfer_scores.process
    try:
        transfer_scores.process=process
        transfer_scores.run()
    finally:
        transfer_scores.process=original
    output=transfer_scores.EVIDENCE/"summary_receipt.json"
    dump(dict(action="score",release=release,started_utc=when,notice=sha(notice),adapter=sha(Path(__file__)),
              output=output.name,sha256=sha(output)),HERE/"score_receipt.json")


if __name__=="__main__":
    main()
