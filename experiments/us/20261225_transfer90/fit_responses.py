"""Matched-seed training for the registered station pooling and memory interventions."""

import argparse
import json
import os
import time
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from responses import (
    EDGE,
    GRUS,
    SHORT,
    VALUE,
    Early,
    Memory,
    base_coeff,
    edge_tensors,
    gather,
    objective,
)
from learn_data import END, HERE, ROOT, START, TRAIN, entry
from daily import dump, sha
from neural import NCOL
from filters import pooled

NETWORK = ROOT / "models"
PROTOCOLS = {"western": ("cas",), "pooled": ("cas", "east", "japan")}
MODELS = SHORT + GRUS
STEPS = 10000
BATCH = 768


def fingerprint():
    return {
        p: sha(HERE / p)
        for p in [
            "fit_responses.py",
            "responses.py",
            "learn_data.py",
            "response_plan.json",
            "development_plan.json",
        ]
    }


def training_years(stop):
    assert stop in (TRAIN, END)
    return list(range(START["cas"], stop + 1))


def inputs(protocol, stop):
    assert stop in (TRAIN, END)
    tables = []
    for tag in PROTOCOLS[protocol]:
        d = pd.read_csv(HERE / f"learn_{tag}.csv")
        assert np.array_equal(np.sort(d.year.unique()), np.arange(START[tag], END + 1))
        tables.append(d.loc[d.year <= stop])
    return pd.concat(tables, ignore_index=True)


def checked(row):
    p = entry(row.source, row.year, row.fold)
    for name, suffix in [("design", ".npz"), ("indices", ".npy"), ("data", ".npy")]:
        if sha(p / (name + suffix)) != getattr(row, name):
            raise RuntimeError(f"Modified sample records at {p}")
    return p


class Samples:
    def __init__(self, protocol, stop, device):
        self.stop = stop
        self.device = device
        self.protocol = protocol
        samples = inputs(protocol, stop)
        n = samples.windows.sum()
        self.values = np.empty((n, NCOL + 90), "f4")
        self.lookup = np.empty((n, 2), "i8")
        geom = {k: [] for k in ("ids", "coords", "values")}
        pos = nq = nt = 0
        self.spans = []
        self.stats = pooled(training_years(stop))
        xx, xy = [], []
        for tag in PROTOCOLS[protocol]:
            start = pos
            for row in samples[samples.source == tag].itertuples():
                p = checked(row)
                count = row.windows
                self.values[pos : pos + count] = np.load(p / "data.npy")
                ij = np.load(p / "indices.npy")
                self.lookup[pos : pos + count] = ij + [nt, nq]
                with np.load(p / "design.npz") as d:
                    assert (
                        d["origins"][-1] + 90
                        < (
                            pd.Timestamp(f"{stop + 1}-01-01")
                            - pd.Timestamp("2000-01-01")
                        ).days
                    )
                    for k in geom:
                        geom[k].append(d[k])
                    nt += len(d["values"])
                    nq += len(d["ids"])
                pos += count
            self.spans.append((start, pos))
            a = np.zeros((len(VALUE), len(VALUE)), dtype="f8")
            b = np.zeros((len(VALUE), 7), dtype="f8")
            for k in range(start, pos, 120000):
                segment = self.values[k : min(k + 120000, pos)]
                x = segment[:, VALUE].astype(float)
                a += x.T @ x
                b += x.T @ segment[:, NCOL : NCOL + 7].astype(float)
            xx.append(a / (pos - start))
            xy.append(b / (pos - start))
        assert pos == n and np.isfinite(self.values).all()
        self.edges = edge_tensors(
            {k: np.concatenate(v) for k, v in geom.items()}, device
        )
        self.A = np.mean(xx, axis=0)
        self.B = np.mean(xy, axis=0)
        if protocol == "western":
            np.testing.assert_allclose(
                self.A, self.stats["A"][np.ix_(VALUE, VALUE)], atol=1e-7
            )
            np.testing.assert_allclose(self.B, self.stats["B"][VALUE, :7], atol=1.0e-7)
        print(protocol, stop, n, self.spans, "edge rows", nt, "queries", nq, flush=True)

    def batch(self, rng, kind, count=BATCH):
        assert count % len(self.spans) == 0
        ix = np.concatenate(
            [rng.integers(a, b, size=count // len(self.spans)) for a, b in self.spans]
        )
        block = torch.from_numpy(self.values[ix]).to(self.device)
        args = (
            gather(self.edges, torch.from_numpy(self.lookup[ix]).to(self.device))
            if kind in EDGE
            else None
        )
        return block[:, :NCOL], args, block[:, NCOL:]


def configure(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def path(protocol, stop, kind, seed):
    assert kind in MODELS and stop in (TRAIN, END)
    return NETWORK / f"{protocol}_{stop}_{kind}_{seed}.pt"


@lru_cache(maxsize=2)
def stats(stop):
    return pooled(training_years(stop))


def model_from(kind, stop, weight=None):
    if kind in GRUS:
        return Memory(kind, stats(stop))
    return Early(
        kind, np.zeros((len(VALUE), 7), dtype="f4") if weight is None else weight
    )


def load(protocol, stop, kind, seed):
    p = path(protocol, stop, kind, seed)
    info = json.loads(p.with_suffix(".json").read_bytes())
    assert info["sha256"] == sha(p) and info["versions"] == fingerprint()
    model = model_from(kind, stop)
    model.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
    return model.eval()


def fit(dataset, kind, seed):
    device = dataset.device
    protocol, stop = dataset.protocol, dataset.stop
    p = path(protocol, stop, kind, seed)
    if p.exists():
        load(protocol, stop, kind, seed)
        print("verified", p.stem, flush=True)
        return
    configure(seed)
    rng = np.random.default_rng(seed)
    versions = fingerprint()
    w = base_coeff(dataset.A, dataset.B, kind)
    model = model_from(kind, stop, w).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0016, weight_decay=0.04)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=STEPS, eta_min=0.00006
    )
    start = time.monotonic()
    track = []
    avg = torch.zeros((), device=device)
    last = 0
    for step in range(1, STEPS + 1):
        x, e, y = dataset.batch(rng, kind)
        opt.zero_grad(set_to_none=True)
        pred = model(x, e)
        loss = objective(kind, pred, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        avg += loss.detach()
        if step in (1, 100, 500, 1000, 2500, 5000, 7500, STEPS):
            if not torch.isfinite(avg):
                raise ArithmeticError("Non-finite objective")
            row = [step, float(avg) / (step - last), round(time.monotonic() - start, 2)]
            track.append(row)
            print(p.stem, *row, flush=True)
            avg.zero_()
            last = step
    assert versions == fingerprint()
    model.cpu().eval()
    tmp = p.with_suffix(".part")
    torch.save(model.state_dict(), tmp)
    info = dict(
        model=p.stem,
        protocol=protocol,
        kind=kind,
        seed=seed,
        last_year=stop,
        samples=len(dataset.values),
        steps=STEPS,
        batch=BATCH,
        versions=versions,
        parameters=sum(v.numel() for v in model.parameters()),
        log=track,
        device=device,
        sha256=sha(tmp),
    )
    dump(info, p.with_suffix(".json"))
    os.replace(tmp, p)
    saved = load(protocol, stop, kind, seed)
    with torch.inference_mode():
        x = x[:32].cpu()
        a = tuple(u[:32].cpu() for u in e) if e is not None else None
        np.testing.assert_array_equal(model(x, a).numpy(), saved(x, a).numpy())


def report():
    rows = []
    for p in sorted(NETWORK.glob("*.pt")):
        if p.stem.split("_")[0] not in PROTOCOLS:
            continue
        d = json.loads(p.with_suffix(".json").read_bytes())
        assert d.pop("versions") == fingerprint() and sha(p) == d["sha256"]
        log = d.pop("log")
        rows.append(dict(**d, seconds=log[-1][-1], loss_last_2500=log[-1][1]))
    pd.DataFrame(rows).to_csv(HERE / "fit_runs.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("protocol", choices=PROTOCOLS)
    p.add_argument("--stop", type=int, choices=[TRAIN, END], default=TRAIN)
    p.add_argument("--runs", nargs="+", choices=MODELS, default=list(MODELS))
    p.add_argument("--seeds", nargs="+", type=int, default=[17, 42])
    p.add_argument("--device", default="cuda")
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    NETWORK.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    if args.report:
        report()
    else:
        dataset = Samples(args.protocol, args.stop, args.device)
        for seed in args.seeds:
            for name in args.runs:
                fit(dataset, name, seed)
        report()
