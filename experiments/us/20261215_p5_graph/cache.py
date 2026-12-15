"""Cache the unmodified Joint path on paired histories. Local-only data."""

from pathlib import Path
import torch as T
import numpy as np
import json, hashlib
from gnss_field.ground_field.v3 import GraphDataset, StationGraphField

root = Path("artifacts/ground_field_v2")
run = root / "tongji_v3/formal_01"
dest = root / "p5_graph"
dest.mkdir(exist_ok=True)
cfg = json.loads((run / "contract.json").read_bytes())
sp = cfg["split"]
plan = np.load(root / "v31_calibration/formal_design.npz")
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
T.set_num_threads(2)
T.backends.cuda.matmul.allow_tf32 = False
with T.inference_mode():
    for seed in (17, 42):
        net = StationGraphField(ds.mean, ds.std).cuda().eval()
        path = run / f"checkpoints/joint_off_mean_{seed}/best.pt"
        net.load_state_dict(T.load(path, weights_only=True, map_location="cpu"))
        ref = np.load(path.parent / "errors.npz")
        for i in list(range(6)) + [7, 10, 13, 6, 9, 12, 8, 11, 14]:
            train = i < 6
            if train:
                ids = plan[f"c_{i}_182"]
                q = plan[f"q_{i}"]
                t = plan["origins"]
                role = "train"
            else:
                ids = np.array(sp["layouts"][ref["layouts"][i - 6]])
                q = np.arange(223)
                t = ref["origins"]
                role = "dev"
            file = dest / f"{seed}_{i}.npz"
            if file.exists():
                continue
            preds = []
            targets = []
            histories = []
            for issue in t:
                o, r, y, m = ds.batch(int(issue), ids, q, role)
                p = net(o, r).mean
                preds.append(p[0] * float(ds.std[0]) + float(ds.mean[0]))
                targets.append(
                    (y[0] * float(ds.std[0]) + float(ds.mean[0])).masked_fill(
                        ~m[0], float("nan")
                    )
                )
                histories.append(o.values[0, :, -8:, 0].clone())
            p, y, x = [T.stack(a).cpu().numpy() for a in (preds, targets, histories)]
            if not train:
                np.testing.assert_allclose(p - y, ref["errors"][i - 6], atol=0.002)
            assert np.isfinite(p).all()
            tmp = file.with_suffix(".tmp.npz")
            np.savez(
                tmp,
                p=p,
                y=y,
                x=x,
                g=ds.geometry["train"][ids],
                q=ds.geometry[role][q],
                origins=t,
                ids=ids,
                queries=q,
                sha=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
            tmp.replace(file)
            print(seed, i, p.shape, flush=True)
