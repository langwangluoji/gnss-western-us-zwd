"""Exercise all four stages on one training-only batch. No checkpoints."""

import json
from pathlib import Path

import numpy as np
import torch

from gnss_field.ground_field.model import gaussian_nll
from gnss_field.ground_field.sobolev import mean_objective
from gnss_field.ground_field.v3 import GraphDataset, StationGraphField


def main():
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    root = Path("artifacts/ground_field_v2")
    data = root / "data_v1"
    cfg = json.loads((root / "refinement_v4_backbone/protocol.json").read_bytes())
    fit = np.asarray(cfg["split"]["fit"])
    groups = np.load(data / "geometry.npz")["train_groups"][fit]
    stations = np.random.default_rng(17).permutation(fit[np.unique(groups, return_index=True)[1]])
    x = np.load(data / "train.npy", mmap_mode="r")
    hours = np.load(data / "hours.npy")
    end = np.searchsorted(hours, np.datetime64("2019", "h").astype(int))
    count, total, squares = np.zeros((3, 3))
    for i in range(0, end, 512):
        v = x[i : min(end, i + 512)][:, fit].astype(float)
        count += np.isfinite(v).sum((0, 1))
        total += np.nansum(v, (0, 1))
        squares += np.nansum(v * v, (0, 1))
    avg = total / count
    std = np.sqrt(squares / count - avg**2)
    report = dict(
        device=device,
        issue="2018-07-01T12",
        fit_count=len(fit),
        context=182,
        queries=64,
        normalization=dict(mean=avg.tolist(), std=std.tolist()),
        variants={},
    )
    for channels in (1, 3):
        mu, sd = avg[:channels], std[:channels]
        ds = GraphDataset(data, fit, mu, sd, device)
        issue = int(np.datetime64(report["issue"], "h").astype(int))
        o, r, y, m = ds.batch(issue, stations[:182], stations[182:246])
        model = StationGraphField(mu, sd, physics="dynamic").to(device)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        record = dict(
            parameters=sum(t.numel() for t in model.parameters()), labels=int(m.sum()), steps={}
        )
        for stage in ("mean", "physics", "scale", "factor"):
            model.set_stage(stage)
            params = [t for t in model.parameters() if t.requires_grad]
            opt = torch.optim.AdamW(params, lr=1e-4)
            for _ in range(2):
                model.zero_grad(set_to_none=True)
                p = model(o, r)
                assert p.mean.shape == (1, 64, 7) and p.factor.shape == (1, 448, 64)
                if stage in ("mean", "physics"):
                    loss = mean_objective(p.mean, y, m, r.geometry, 0.25)
                elif stage == "scale":
                    sigma = (p.factor.square().sum(-1) + p.diagonal_std.square()).sqrt().view_as(y)
                    loss = (sigma.log() + 0.5 * ((p.mean - y) / sigma).square())[m].mean()
                else:
                    loss = gaussian_nll(
                        p.mean.flatten(1),
                        p.factor,
                        p.diagonal_std,
                        y.flatten(1),
                        m.flatten(1),
                        p.inverse,
                    )
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                assert torch.isfinite(loss) and norm > 0
                opt.step()
            record["steps"][stage] = 2
        if device == "cuda":
            record["peak_allocated_MiB"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        report["variants"][str(channels)] = record
        print(record, flush=True)
        del opt, model, params, p, loss
    Path("experiments/us/20261212_station_graph/smoke.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf8"
    )


if __name__ == "__main__":
    main()
