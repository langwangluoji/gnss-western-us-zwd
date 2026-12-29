"""Publish 512 paired contrasts per experiment from verified local simulations.

Run without arguments to verify the two public simultaneous tests using NumPy.
Use --export only after line_scores.py and planar_verify.py on the training host.
"""
import csv
import hashlib
import json
from itertools import product
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ART = HERE.parents[2] / "artifacts/ground_field_v2/attention_field"
LINE = HERE / "line_results"
PLANE = HERE / "planar_results"
BACKBONES = ("attention", "111")
SEEDS = (17, 42)


def write(path, data):
    if path.exists() and path.read_bytes() != data:
        raise RuntimeError(f"Changed evidence for {path.name}")
    path.write_bytes(data)


def table(path, names, array):
    assert array.shape == (512, len(names)) and np.isfinite(array).all()
    rows = [",".join(names)] + [",".join(map(str, row)) for row in array.tolist()]
    write(path, ("\n".join(rows) + "\n").encode())


def line_values():
    import torch
    from line_model import LagBank, simulate, oracle
    torch.set_num_threads(1)
    x, _, _ = simulate(np.random.default_rng([122936, 0]), 512, "east")
    ref = oracle(x)[0]
    rows = {}
    for seed, k, name in product(SEEDS, (1, 4), "ABCD"):
        folder = ART / "line" / f"{name}{k}_{seed}"
        path = folder / "last.pt"
        rec = json.loads((folder / "receipt.json").read_bytes())
        assert rec["checkpoint"] == hashlib.sha256(path.read_bytes()).hexdigest()
        model = LagBank(name, k)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["weights"])
        with torch.no_grad():
            error = (model(torch.from_numpy(x)).numpy() - ref)**2
        rows[name, k, seed] = error.mean(1) - error[:, 0]
    results = {}
    for (a, b), seed in product(["AB", "CD"], SEEDS):
        results[f"{a}{b}_{seed}"] = ((rows[a, 1, seed]-rows[b, 1, seed])
                                     - (rows[a, 4, seed]-rows[b, 4, seed]))
    table(LINE/"paired.csv", results, np.column_stack(list(results.values())))


def plane_values():
    src = ART / "planar/evaluation"
    PLANE.mkdir(exist_ok=True)
    receipt = json.loads((src / "receipt.json").read_bytes())
    for name, item in receipt["outputs"].items():
        path = src / f"{name}.csv"
        data = path.read_bytes()
        assert hashlib.sha256(data).hexdigest() == item["sha256"]
        write(PLANE / path.name, data)
    for name in ("lock.json", "receipt.json"):
        write(PLANE / name, (src / name).read_bytes())
    data = []
    for template in (80, 81):
        panels = []
        for network, gap in product(("even", "thin", "cluster"), ("dispersed", "contiguous")):
            columns = {}
            with np.load(src / f"pred_{template}_{network}_{gap}.npz") as arr:
                mu = arr["conditional"][:, :, 0]
                for b, metric, seed in product(BACKBONES, ("point", "difference"), SEEDS):
                    def loss(v):
                        x = arr[f"{b}_{v}_{seed}"][:, :, 0] - mu
                        if metric == "difference":
                            x = x[:, ::2] - x[:, 1::2]
                        return (x**2).reshape(8, 256, -1).mean((0, 2))
                    columns[f"{b}_{metric}_{seed}"] = loss("D") - loss("C")
            panels.append(np.column_stack(list(columns.values())))
        data.append(np.mean(panels, axis=0))
    table(PLANE/"paired.csv", columns, np.concatenate(data))
    for model, seed in product(BACKBONES, SEEDS):
        for v in ("C", "D"):
            name = f"{model}_{v}_{seed}"
            write(PLANE/(name+".json"), (ART/"planar"/name/"receipt.json").read_bytes())


def read(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def verify(kind):
    on_line = kind == "line"
    dest = LINE if on_line else PLANE
    records = read(dest/("capacity.csv" if on_line else "primary.csv"))
    names = (["AB", "CD"] if on_line else
             [f"{b}_{m}" for b in BACKBONES for m in ("point", "difference")])
    header = [f"{x}_{s}" for x in names for s in SEEDS]
    assert list(read(dest/"paired.csv")[0]) == header
    values = np.loadtxt(dest/"paired.csv", delimiter=",", skiprows=1).reshape(512, len(names), 2)
    if not on_line:
        values = np.concatenate((values, values[:, :2] - values[:, 2:]), axis=1)
        assert len(records) == 6
        assert [(r["contrast"], r["endpoint"]) for r in records] == list(product(
            ("attention_D-C", "111_D-C", "attention_D-C_minus_111_D-C"), ("point", "difference")))
        rng = np.random.default_rng(99375)
        w = np.hstack([rng.multinomial(256, np.ones(256)/256, size=4096) for _ in range(2)])
        boot = w @ values.mean(2)/512
        fields = ["delta_mse", "simultaneous_low", "simultaneous_high"]
    else:
        assert [r["contrast"] for r in records] == ["A-B", "C-D"]
        rng = np.random.default_rng(7319)
        boot = values.mean(2)[rng.integers(512, size=(4096, 512))].mean(1)
        fields = ["interaction", "sim_lo", "sim_hi"]
    mu = values.mean((0, 2))
    sd = boot.std(0, ddof=1)
    c = np.quantile(np.max(np.abs((boot-mu)/sd), axis=1), .95)
    expect = np.column_stack([mu, mu-c*sd, mu+c*sd, values.mean(0)])
    actual = [[float(row[k]) for k in fields + ["seed17", "seed42"]] for row in records]
    np.testing.assert_allclose(actual, expect, rtol=0, atol=1e-10)
    for i, r in enumerate(records):
        if on_line:
            good = expect[i, 1] > 0 and min(expect[i, 3:]) > 0
            assert r["support"] == str(bool(good))
        elif i < 4:
            good = expect[i, 2] < 0 and max(expect[i, 3:]) < 0
            assert int(r["support_benefit"]) == good
    print(kind, "verified", len(records), "paired simultaneous tests")


if __name__ == "__main__":
    if "--export" in sys.argv:
        line_values()
        if "--line-only" not in sys.argv:
            plane_values()
    verify("line")
    if "--line-only" not in sys.argv:
        verify("plane")
