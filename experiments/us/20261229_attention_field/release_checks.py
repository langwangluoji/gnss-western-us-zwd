"""Verify lightweight evidence and export a local-only inference package.

Usage after scoring and the two frozen diagnostic jobs:
  python -B release_checks.py --from-archive
  python -B release_checks.py
Only the first invocation needs PyTorch and private checkpoints.
"""
from pathlib import Path
import csv
import hashlib
import json
import sys
from itertools import product

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ART = ROOT/"artifacts/ground_field_v2"
RUN = ART/"attention_field"
DEST = HERE/"resources"
SEEDS = (17,42)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def retain(path, data):
    if path.is_file():
        assert path.read_bytes() == data, f"Changed receipt {path}"
        return
    path.write_bytes(data)


def package():
    import torch
    from real_models import source, make
    from test_real_models import inputs
    torch.set_num_threads(1)
    results = read(HERE/"real_results/scores.json")
    chosen = results["decisions"]["selected"]
    assert chosen in ("111", "111_D", "attention_D")
    local = RUN/"selected"
    local.mkdir(exist_ok=True)
    split = chosen.split("_")
    base, variant = split if len(split)==2 else (chosen,"base")
    definition = (HERE/"real_models.py").read_text(encoding="utf8")
    standalone = definition[definition.index("class HistoryRead"):definition.index("def make_arm")]
    imports = b'import sys\ncore=sys.modules[__name__]\nLAGS=(0,1,2,3,6,12,24)\nBACKBONES=("attention","111")\n'
    settings = f"\n\ndef selected():\n    return make({base!r}, {variant!r})\n"
    public_code = source + b"\n" + imports + (standalone+settings).encode()
    path = local/"wet_delay.py"
    retain(path, public_code)
    import types
    exported = types.ModuleType("wet_delay")
    sys.modules[exported.__name__] = exported
    exec(compile(public_code,str(path),"exec"),exported.__dict__)
    data = inputs(q=11)
    for seed in SEEDS:
        tag = f"{chosen}_{seed}"
        checkpoint = (ART/"field_learning/fit" if variant=="base" else RUN/"real") / tag/"final.pt"
        assert results["receipts"][tag]["weights"] == sha(checkpoint)
        target = local/f"seed{seed}.pt"
        retain(target,checkpoint.read_bytes())
        weights = torch.load(target, weights_only=True,map_location="cpu")
        with torch.no_grad():
            original = make(base, variant).eval()
            original.load_state_dict(weights)
            model = exported.selected().eval()
            model.load_state_dict(weights)
            out = model(*data)
            torch.testing.assert_close(out, original(*data), rtol=0,atol=0)
            assert torch.isfinite(out[0]).all() and out[0].shape == (2,11,7)
    summary = {"selected":chosen, "training":"2016-2018", "assessment":"2019 development",
               "steps":26000, "weights_are_separate":True, "module":sha(path),
               "weights":{s:sha(local/f"seed{s}.pt") for s in SEEDS}}
    receipt = (json.dumps(summary, indent=2)+"\n").encode()
    retain(local/"manifest.json",receipt)
    retain(DEST/"selected.json",receipt)
    print("Local inference module exactly reproduced both selected models on CPU.")


def export():
    DEST.mkdir(exist_ok=True)
    source = RUN/"real"
    for f in ["replay.json","cost.json","cost_samples.json","lock.json"]:
        retain(DEST/f,(source/f).read_bytes())
    entries = []
    for base, variant, s in product(["111","attention"],"CD",SEEDS):
        tag = f"{base}_{variant}_{s}"
        folder = source/tag
        rec = read(folder/"receipt.json")
        for name,field in [("final.pt","weights"),("last.pt","checkpoint"),
                           ("errors.npz","dev"),("log.jsonl","curve")]:
            assert rec[field] == sha(folder/name)
        curve = [json.loads(a) for a in (folder/"log.jsonl").read_bytes().splitlines()]
        assert [q["step"] for q in curve] == list(range(1000,26001,1000))
        if s == 17:
            pilot = read(source/"pilot"/tag/"receipt.json")
            assert pilot["steps"] == rec["resumed_from"] == 1000
            assert pilot["monitor"] == curve[0]["score"]
            rec["pilot_session_s"] = pilot["last_session_s"]
        entries.append(rec)
    retain(DEST/"runs.json",(json.dumps(entries,indent=2)+"\n").encode())
    package()


def verify():
    from synthetic_evidence import verify as synth
    from score_verify import check_files
    import pandas as pd
    synth("line")
    synth("plane")
    manifest, _ = check_files(HERE/"real_results")
    summary = read(DEST/"selected.json")
    assert manifest["decisions"]["selected"] == summary["selected"]
    for s,key in summary["weights"].items():
        assert key == manifest["receipts"][summary["selected"]+"_"+s]["weights"]
    p = HERE/"planar_results"
    panel = read(p/"receipt.json")
    assert panel["lock"] == sha(p/"lock.json")
    for name,info in panel["outputs"].items():
        assert sha(p/(name+".csv")) == info["sha256"]
    runs = read(DEST/"runs.json")
    assert len(runs)==8
    assert sha(DEST/"replay.json") == manifest["replay"]
    for r in runs:
        key = f"{r['arm']}_{r['seed']}"
        assert all(r[k]==v for k,v in manifest["receipts"][key].items())
        assert r["steps"]==26000 and r["lock"]==sha(DEST/"lock.json")
    updates = sum(int(q["steps"]) for q in csv.DictReader(
        (HERE/"line_results/runs.csv").read_text(encoding="utf8").splitlines()))
    for name, key in read(p/"lock.json")["weights"].items():
        rec = read(p/(name+".json"))
        assert key == rec["checkpoint"] and rec["updates"]==5000
        updates += rec["updates"]
    updates += sum(r["steps"] for r in runs)
    assert updates == 328000
    cost = read(DEST/"cost.json")
    assert cost["samples"] == sha(DEST/"cost_samples.json")
    raw = read(DEST/"cost_samples.json")
    assert len(raw)==len(cost["rows"])==48
    for c,r in zip(cost["rows"],raw,strict=True):
        assert all(c[k]==v for k,v in r.items() if k!="ms")
        assert len(r["ms"])==48 and min(r["ms"])>0
        assert c["peak_MiB"]>0 and c["counted_flops"]>0
        np.testing.assert_allclose([c["median_ms"],c["p90_ms"]],np.quantile(r["ms"],[.5,.9]))
        expect = 471883 if c["backbone"]=="111" else 472317
        assert c["parameters"] == expect + (586 if c["variant"]!="base" else 0)
    for name,count in [("read",8),("calibration",12)]:
        folder = HERE/(name+"_results")
        audit = read(folder/"audit.json")
        assert audit["exact_replays"] == count
        for f,key in audit["files"].items():
            assert sha(folder/f)==key
    marg = pd.read_csv(HERE/"calibration_results/marginals.csv")
    assert len(marg)==144
    assert (marg.query("period=='now' and seed=='both'").records==33214*6).all()
    assert ((marg.coverage50<=marg.coverage90)&(marg.coverage90<=marg.coverage95)).all()
    changes = pd.read_csv(HERE/"read_results/changes.csv")
    assert len(changes)==36
    np.testing.assert_allclose(changes.changed_mm-changes.normal_mm,changes.delta_rmse_mm,atol=1e-10)
    print("Verified",updates,"new updates, four original control replays,",
          "48 runtime profiles and both frozen diagnostics.",summary["selected"])


if __name__=="__main__":
    if "--from-archive" in sys.argv:
        export()
    verify()
