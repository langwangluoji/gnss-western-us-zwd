"""Export an importable PyTorch module without any training data or device setup.

Only named top-level definitions are copied, as text. The top-level
experiments import historical inputs on startup. An exported model instead
takes explicit observations and geometry. No machine paths are embedded.
"""

import argparse
import ast
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
US = HERE.parent
BLOCKS = [
    (
        "20261215_v37_dynamics/model.py",
        "mlp normalize clocks gather links Field objective",
    ),
    ("20261216_v38_scale/scale.py", "Router ZeroMessage"),
    ("20261216_v39_history/history.py", "History"),
    (
        "20261216_v39_history/dynamics.py",
        "Decode Process local temporal masked_avg copula risk",
    ),
    ("20261216_v310_transport/transport.py", "Sequence Transport composite"),
    ("20261216_v311_memory/dual.py", "Background Dual"),
    ("20261216_v40_evolution/evolution.py", "window Evolution"),
    ("20261216_v45_temporal/encoders.py", "limits Bank Candidate"),
    ("20261217_v48_joint/joint.py", "Model"),
    ("20261218_v57_frozen/cnn57.py", "inputs CNN"),
    ("20261218_v58_transfer/compare58.py", "Patch Graph"),
    (
        "20261225_field_learning/experiment.py",
        "PANEL SECOND mute constant_height reset_delta Experiment marginal",
    ),
    (
        "20261225_field_learning/attention_model.py",
        "ff clock norm take Temporal neighbourhood RelativeRead AttentionField",
    ),
]

PREAMBLE = '''"""Standalone western wet-delay networks. Requires PyTorch. See portable.py for provenance.

  net = Experiment("111")  # full model, also compatible with the 40k weights
  net.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
  pred, _, (scale, memory, factors) = net(x, g, q, active, hour)
  mm = 45 * pred + 80

x in mm has shape [batch, references, 337], chronologically ordered, with NaN
for missing reports. Use at least 64 reference slots and pad unused slots
with NaN (geography finite, active False). g and q contain eight geometry
channels. hour is an int64 vector of nominal Unix hours. active is a boolean
reference mask. No query observations enter this model. For older CNN, Patch
and Graph adapters pass x[..., -168:], g, q, active and convert to mm as above.
"""
import math
import torch as t
from torch import nn
from torch.nn import functional as F
'''


def names_for(x):
    if isinstance(x, (ast.ClassDef, ast.FunctionDef)):
        return [x.name]
    if isinstance(x, ast.Assign):
        return [u.id for u in x.targets if isinstance(u, ast.Name)]
    return []


def collect():
    out = [PREAMBLE]
    seen = set()
    for source, names in BLOCKS:
        src = (US / source).read_text(encoding="utf-8-sig")
        lines = src.splitlines()
        wanted = set(names.split())
        assert not seen & wanted
        out.append("# " + source)
        for item in ast.parse(src).body:
            k = set(names_for(item)) & wanted
            if not k:
                continue
            start = min(
                [item.lineno] + [d.lineno for d in getattr(item, "decorator_list", [])]
            )
            section = "\n".join(lines[start - 1 : item.end_lineno])
            if "Experiment" in k:
                section = section.replace(
                    "class Experiment(j.Model):", "class Experiment(Model):"
                )
            out.append(section)
            seen.update(k)
        if not wanted <= seen:
            raise ValueError((source, wanted - seen))
    text = "\n\n\n".join(out) + "\n"
    ast.parse(text)
    return text.encode("utf8")


def write(file):
    data = collect()
    file.parent.mkdir(parents=True, exist_ok=True)
    if file.exists() and file.read_bytes() != data:
        raise FileExistsError("Use a new path for a changed code snapshot.")
    if not file.exists():
        with file.open("xb") as f:
            f.write(data)
    print(file.name, len(data), hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path, help="New output file, e.g. wet_field.py")
    write(p.parse_args().file)
