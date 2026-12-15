"""Replay frozen Joint factors. Local cache only."""

from pathlib import Path
import numpy as np
import torch, json, hashlib
from gnss_field.ground_field.v3 import GraphDataset, StationGraphField

root = Path("artifacts/ground_field_v2")
run = root / "tongji_v3/formal_01"
cache = root / "assim_1215"
cache.mkdir(exist_ok=True)
cfg = json.loads((run / "contract.json").read_bytes())
sp = cfg["split"]
n = cfg["normalization"]
ds = GraphDataset(
    root / "data_v1",
    sp["fit"],
    n["mean"][:1],
    n["std"][:1],
    device="cuda",
    calibration=sp["calibration"],
    paired_layout=True,
)
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32 = False
with torch.inference_mode():
    for seed in (17, 42):
        net = StationGraphField(ds.mean, ds.std).cuda().eval()
        path = run / f"checkpoints/joint_off_factor_{seed}/best.pt"
        net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        ref = np.load(run / f"checkpoints/joint_off_mean_{seed}/errors.npz")
        for i, key in enumerate(ref["layouts"]):
            if not key.endswith("0.2"):
                continue
            dest = cache / f"cal_p4_{seed}_{i}.npz"
            hours = np.load(root / "data_v1/hours.npy")
            cut = int(np.datetime64("2019-01-01", "h").astype(int))
            origins = np.linspace(hours[0] + 719, cut - 7, 90, dtype=int)
            assert max(origins) + 6 < cut and len(sp["calibration"]) == 120
            rows = []
            for t in origins:
                o, q, y, m = ds.batch(
                    int(t), sp["layouts"][key], sp["calibration"], "calibration"
                )
                p = net(o, q)
                std = float(ds.std[0])
                e = ((p.mean - y) * std).masked_fill(~m, float("nan"))[0]
                rows.append(
                    (
                        e.cpu().numpy(),
                        (p.factor[0] * std).reshape(120, 7, -1).cpu().numpy(),
                        (p.diagonal_std[0] * std).reshape(120, 7).cpu().numpy(),
                    )
                )
            e, u, d = map(np.stack, zip(*rows))
            assert np.isfinite(u).all() and (d > 0).all()
            np.savez(
                dest,
                e=e,
                u=u,
                d=d,
                origins=origins,
                sha=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
            print(dest, e.shape, flush=True)
