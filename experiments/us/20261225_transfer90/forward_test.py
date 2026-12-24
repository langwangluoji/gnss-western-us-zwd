"""Earlier weather years only. Score component forecasts before combining near and late leads."""

import argparse
import time

import numpy as np
import pandas as pd
import torch
from fit_responses import EDGE, MODELS, PROTOCOLS, load, path, stats
from learn_data import HERE, ROOT, SOURCES, TRAIN, END, entry
from responses import edge_tensors, gather
from compare import windows
from filters import direct
from spec import PRIMARY, BANDS
from verification import (
    ENDPOINTS,
    averages,
    band_reduce,
    collapse,
    eligibility,
    statistics,
    save_table,
)

REPORT = ROOT / "forward"
POINTS = ("D1", "D2-7", "D1-7", "D8-14", "D15-30", *PRIMARY)
NEAR = POINTS[:3]


@torch.inference_mode()
def single(net, x, graph=None, batch=4096):
    device = next(net.parameters()).device
    xx = torch.from_numpy(x.reshape(-1, x.shape[-1]))
    preds = []
    for start in range(0, len(xx), batch):
        b = xx[start : start + batch].to(device)
        args = None
        if graph is not None:
            i = torch.arange(start, start + len(b), device=device)
            args = gather(graph, torch.stack([i // x.shape[1], i % x.shape[1]], 1))
        preds.append(net(b, args).cpu().numpy())
    result = np.concatenate(preds).reshape(*x.shape[:2], -1)
    assert np.isfinite(result).all()
    return result


def ensemble(members, x, graph=None):
    return np.mean([single(net, x, graph) for net in members], axis=0, dtype="f4")


class Labels:
    def __init__(self, d):
        self.mu = windows(d["mu"])
        self.scale = windows(d["scale"])
        self.truth = windows(d["y"]).astype(float)
        self.n = np.isfinite(d["y"]).sum(0)
        self.valid = np.isfinite(self.truth)
        self.count = band_reduce(self.valid, self.valid)
        self.keep = eligibility(self.truth, self.n)
        self.y = averages(self.truth, self.valid, self.count)
        assert self.y.shape == self.keep.shape

    def score(self, pred):
        count = pred.shape[-1]
        assert count in (7, 90)
        use = POINTS if count == 90 else NEAR
        ix = [ENDPOINTS.index(k) for k in use]
        if count == 7:
            value = np.where(self.valid[:, :, :7], pred, 0.0)
            b = np.stack(
                [
                    value[:, :, s - 1 : t].sum(-1, dtype=float)
                    for s, t in (BANDS[k] for k in use)
                ],
                -1,
            ) / np.maximum(1, self.count[..., ix])
        else:
            b = averages(pred, self.valid, self.count)[:, :, ix]
        st = statistics(b, self.y[:, :, ix], self.keep[:, :, ix])
        output = collapse(st)
        return pd.DataFrame(dict(endpoint=use, **output))

    def absolute(self, norm):
        m = norm.shape[-1]
        return np.maximum(0, self.mu[:, :, :m] + self.scale[:, :, :m] * norm)


def eval_group(protocol, models, seeds, regions, device, store):
    for tag in models:
        for s in seeds:
            if not path(protocol, TRAIN, tag, s).is_file():
                raise RuntimeError(
                    "Missing completed pair: " + path(protocol, TRAIN, tag, s).stem
                )
    runs = {
        name: [load(protocol, TRAIN, name, s).to(device) for s in seeds]
        for name in models
    }
    ridge = direct(stats(TRAIN), end=1)
    begin = time.monotonic()
    for reg in regions:
        samples = pd.read_csv(HERE / f"learn_{reg}.csv")
        for row in samples[samples.year > TRAIN].itertuples():
            assert row.year <= END
            p = entry(reg, row.year, row.fold) / "design.npz"
            with np.load(p) as f:
                d = dict(f)
            obs = Labels(d)
            x = d["features"]
            edges = edge_tensors(d, device)
            all_rows = []
            local = REPORT / reg / f"{row.year}_{row.fold}"
            local.mkdir(exist_ok=True, parents=True)

            def add(name, seed, pred):
                a = obs.score(pred)
                a["source"], a["year"], a["fold"] = reg, row.year, row.fold
                a["model"], a["seed"], a["protocol"] = name, seed, protocol
                all_rows.append(a)

            for label in ("mu", "season", "twelve"):
                add(label, 0, windows(d[label]))
            add("mean", 0, windows((d["mu"] + d["season"] + d["twelve"]) / 3.0))
            add("linear", 0, obs.absolute(x[:, :, :196] @ ridge[:196, :7].astype("f4")))
            for kind, members in runs.items():
                values = []
                for seed, net in zip(seeds, members):
                    out = single(net, x, edges if kind in EDGE else None)
                    add(kind, seed, obs.absolute(out))
                    values.append(out)
                mean = np.mean(values, axis=0, dtype="f4")
                add(kind, 0, obs.absolute(mean))
                if store and reg != "cas":
                    np.save(local / f"{protocol}_{kind}.npy", mean)
            all_rows = pd.concat(all_rows, ignore_index=True)
            save_table(all_rows, protocol, local)
            print(
                reg, row.year, row.fold, round(time.monotonic() - begin, 1), flush=True
            )


def risk_table(d):
    z = d[d.seed == 0].copy()
    assert (z.sites > 0).all() and z.rmse.notna().all()
    cols = ["protocol", "source", "year", "model", "endpoint"]
    yr = z.groupby(cols).rmse.mean().reset_index()
    base = (
        yr[yr.model == "season"]
        .set_index([k for k in cols if k != "model"])
        .rmse.rename("base")
    )
    yr = yr.join(base, on=base.index.names, validate="many_to_one")
    yr["risk"] = np.log(yr.rmse / yr.base)
    yearly = []
    for name, group in yr.groupby(["protocol", "source", "year", "model"]):
        item = dict(zip(["protocol", "source", "year", "model"], name))
        idx = group.set_index("endpoint")
        item["near"] = idx.loc[["D1", "D2-7"], "risk"].mean()
        item["far"] = (
            idx.loc[list(PRIMARY), "risk"].mean() if "D90" in idx.index else np.nan
        )
        item.update(idx.rmse.to_dict())
        yearly.append(item)
    return pd.DataFrame(yearly)


def summarize(protocols, regions):
    all_rows = []
    for prot in protocols:
        for reg in regions:
            for y in range(TRAIN + 1, END + 1):
                for j in range(3 if reg == "cas" else 4):
                    f = REPORT / reg / f"{y}_{j}" / (prot + ".csv")
                    a = pd.read_csv(f)
                    assert not a.duplicated(["model", "seed", "endpoint"]).any()
                    all_rows.append(a)
    rows = pd.concat(all_rows, ignore_index=True)
    annual = risk_table(rows)
    save_table(annual, "forward_years", HERE)
    methods = ["protocol", "source", "model"]
    fields = [k for k in annual if k not in [*methods, "year"]]
    score = annual.groupby(methods)[fields].mean().reset_index()
    save_table(score, "forward_risk", HERE)
    byseed = (
        rows.groupby(["protocol", "source", "model", "seed", "endpoint"])[
            ["rmse", "bias", "mae", "mse"]
        ]
        .mean()
        .reset_index()
    )
    save_table(byseed, "forward_seeds", HERE)
    print(
        score[["protocol", "source", "model", "near", "far", "D1", "D2-7", "D31-90"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("protocols", nargs="+", choices=list(PROTOCOLS))
    p.add_argument("--summarize", action="store_true")
    p.add_argument("--runs", nargs="+", choices=MODELS, default=list(MODELS))
    p.add_argument("--sources", nargs="+", choices=SOURCES, default=list(SOURCES))
    p.add_argument("--seeds", nargs="+", type=int, default=[17, 42])
    p.add_argument("--device", default="cuda")
    p.add_argument("--store", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(3)
    if not args.summarize:
        for prot in args.protocols:
            eval_group(
                prot, args.runs, args.seeds, args.sources, args.device, args.store
            )
    summarize(args.protocols, args.sources)
