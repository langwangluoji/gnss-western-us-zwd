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
            for lag in (0, 1, 3):
                dest = cache / f"{seed}_{i}_{lag}.npz"
                if dest.exists():
                    continue
                rows = []
                for t in ref["origins"][int(lag > 0) :]:
                    o, q, y, m = ds.batch(
                        int(t) - lag,
                        sp["layouts"][key],
                        np.arange(223),
                        "dev",
                        leads=(0,) if lag else tuple(range(7)),
                    )
                    p = net(o, q)
                    std = float(ds.std[0])
                    e = ((p.mean - y) * std).masked_fill(~m, float("nan"))[0]
                    rows.append(
                        (
                            e.cpu().numpy(),
                            (p.factor[0] * std)
                            .reshape(223, e.shape[1], -1)
                            .cpu()
                            .numpy(),
                            (p.diagonal_std[0] * std).reshape(e.shape).cpu().numpy(),
                        )
                    )
                e, u, d = map(np.stack, zip(*rows))
                if lag == 0:
                    np.testing.assert_allclose(e, ref["errors"][i], atol=0.002)
                assert np.isfinite(u).all() and (d > 0).all()
                np.savez(
                    dest,
                    e=e,
                    u=u,
                    d=d,
                    origins=ref["origins"][int(lag > 0) :],
                    sha=hashlib.sha256(path.read_bytes()).hexdigest(),
                )
                print(dest, e.shape, flush=True)
