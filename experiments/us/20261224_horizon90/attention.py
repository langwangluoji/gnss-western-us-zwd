"""Two-layer temporal attention control on the same 14 issue-history vectors."""

import argparse
import json
import time

import numpy as np
import torch
from daily import HERE, OUT, dump, sha
from neural import CONTEXT, HIST, NCOL, NCHAN, NET, criterion
from torch import nn

ROOT = OUT / "attention"
PARAMS = dict(
    batch=768,
    steps=10000,
    lr=0.0008,
    end_lr=0.00004,
    wd=0.04,
    width=48,
    nhead=4,
    hidden=96,
    dropout=0.1,
    seeds=[17, 42],
)


class Temporal(nn.Module):
    def __init__(self):
        super().__init__()
        self.vector = nn.Linear(NCHAN, 48)
        self.context = nn.Linear(CONTEXT, 48)
        self.position = nn.Parameter(torch.randn(1, 15, 48) * 0.04)
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    48, 4, 96, 0.1, "gelu", batch_first=True, norm_first=True
                )
                for _ in range(2)
            ]
        )
        self.out = nn.Sequential(nn.LayerNorm(48), nn.Linear(48, 90))

    def forward(self, x):
        obs = self.vector(x[:, :HIST].reshape(-1, 14, NCHAN))
        query = self.context(x[:, HIST:])[:, None, :]
        z = torch.cat((obs, query), 1) + self.position.to(obs.dtype)
        for block in self.layers:
            z = block(z)
        return self.out(z[:, -1])


def file(seed):
    return ROOT / f"token_{seed}.pt"


def train(device):
    ROOT.mkdir(exist_ok=True, parents=True)
    x = NET / "training.npy"
    digest = sha(x)
    assert digest == json.loads((NET / "cache.json").read_bytes())["sha256"]
    cache = np.load(x, mmap_mode="r")
    assert cache.shape == (2879034, NCOL + 90)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    use_bf = (device == "cuda") and torch.cuda.is_bf16_supported()
    runs = []
    for seed in PARAMS["seeds"]:
        dest = file(seed)
        rec = dest.with_suffix(".json")
        if dest.exists() and rec.exists():
            item = json.loads(rec.read_bytes())
            assert (
                item["params"] == PARAMS
                and item["sha256"] == sha(dest)
                and item["cache"] == digest
            )
            runs.append(item)
            continue
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        if device == "cuda":
            torch.cuda.manual_seed_all(seed)
        net = Temporal().to(device)
        params = sum(p.numel() for p in net.parameters())
        opt = torch.optim.AdamW(
            net.parameters(), lr=PARAMS["lr"], weight_decay=PARAMS["wd"]
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=PARAMS["steps"], eta_min=PARAMS["end_lr"]
        )
        start = time.monotonic()
        log = []
        for j in range(1, PARAMS["steps"] + 1):
            sample = torch.from_numpy(
                cache[rng.integers(len(cache), size=PARAMS["batch"])]
            ).to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device, dtype=torch.bfloat16, enabled=use_bf
            ):
                pred = net(sample[:, :NCOL])
            loss = criterion(pred.float(), sample[:, NCOL:], "direct")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()
            if j in (1, 125, 250) or j % 500 == 0:
                assert torch.isfinite(loss)
                log.append(
                    [j, float(loss.detach()), round(time.monotonic() - start, 2)]
                )
                print(seed, log[-1], flush=True)
        tmp = dest.with_suffix(".part")
        torch.save(net.cpu().eval().state_dict(), tmp)
        item = dict(
            seed=seed,
            params=PARAMS,
            device=device,
            torch=str(torch.__version__),
            bf16=use_bf,
            sha256=sha(tmp),
            n_params=params,
            cache=digest,
            log=log,
        )
        dump(item, rec)
        tmp.replace(dest)
        runs.append(item)
    dump(runs, HERE / "attention_runs.json")


def models(device="cpu"):
    runs = json.loads((HERE / "attention_runs.json").read_bytes())
    seq = []
    for r in runs:
        model = Temporal()
        p = file(r["seed"])
        assert r["params"] == PARAMS and r["sha256"] == sha(p)
        model.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
        seq.append(model.eval().to(device))
    assert len(seq) == 2
    return seq


@torch.inference_mode()
def infer(x, nets):
    device = next(nets[0].parameters()).device
    by = []
    for model in nets:
        a = [
            model(v.to(device)).cpu().numpy()
            for v in torch.from_numpy(x.reshape(-1, NCOL)).split(4096)
        ]
        by.append(np.concatenate(a).reshape(*x.shape[:2], 90))
    return np.stack(by)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    torch.set_num_threads(3)
    train(parser.parse_args().device)
