"""Run real masked-batch forward/backward checks without updating weights."""

import json
import torch
import numpy as np
from e1_train import configure, train


def check():
    torch.set_num_threads(3)
    cfg = json.loads((train.ROOT / "tongji_v3/formal_01/contract.json").read_bytes())
    with np.load(train.ROOT / "refinement_v4_backbone/samples_17.npz") as f:
        samples = dict(f)
    ds = train.dataset(cfg, "space", "cpu")
    batch = train.make_batch(ds, samples, 0, "mean", 720)
    obs, req, y, m = batch
    for phase in range(3):
        torch.manual_seed(17)
        arm = configure(phase)
        net = train.StationGraphField(
            ds.mean, ds.std, adaptive_time=phase != 0
        ).set_stage("mean")
        loss = train.objective(net, batch, "mean")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            net.parameters(), 1.0, error_if_nonfinite=True
        )
        assert norm > 0 and torch.isfinite(loss)
        with torch.no_grad():
            pred = net(obs, req).mean
            assert pred.shape == y.shape and torch.isfinite(pred).all()
            original = obs.values.clone()
            obs.values.fill_(float("nan"))
            g = net.geo(obs.geometry)
            h, active, w = net.time(
                obs,
                g,
                net.lead(req.leads.long()),
                net.mean,
                net.std,
                net.windows,
                net.adaptive_time,
            )
            assert not active.any() and not w.any() and not h.any()
            obs.values.copy_(original)
        print(
            arm,
            sum(p.numel() for p in net.parameters() if p.requires_grad),
            float(loss.detach()),
            float(norm),
            flush=True,
        )


if __name__ == "__main__":
    check()
