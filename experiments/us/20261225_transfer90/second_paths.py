"""Issue the secondary model, with matched ablations isolated before verification."""

import argparse
import time
import numpy as np
import pandas as pd
import torch

from transfer_setup import HERE, REGIONS, YEARS, sha
from casework import frames, network, prepare, complete, Save, report
from refit import names, selection, SEEDS, DECISION
from responses import EDGE, SHORT, GRUS, edge_tensors, gather
from fit_responses import END, load, path, fingerprint, configure
from forward_test import single
from carry import ARMS, RAW, calendar, directions, trajectory
from learn_data import local
from neural import features
from compare import windows
from verification import save_table

HEADS = ("fixed", "adaptive")
MESSAGES = ("range_km", "east_km", "north_km", "abs_height_m", "effective", "subdaily")
CARRY = tuple(ARMS) + RAW
NEARS = tuple("near_" + k for k in (*SHORT, "other"))
LONGS = tuple("long_" + k for k in (*GRUS, "other"))
TAGS = NEARS + LONGS


def code():
    version = fingerprint()
    for name in [
        "casework",
        "second_paths",
        "refit",
        "forward_test",
        "carry",
        "observations",
    ]:
        version[name] = sha(HERE / (name + ".py"))
    version["choice"] = sha(DECISION)
    version["refit"] = sha(HERE / "refit_schedule.json")
    for p, k in names(selection()).values():
        for s in SEEDS:
            key = path(p, END, k, s)
            version[key.stem] = sha(key)
    return version


def load_models(device):
    return {
        key: [load(p, END, k, s).to(device) for s in SEEDS]
        for key, (p, k) in names(selection()).items()
    }


@torch.inference_mode()
def attention(net, x, graph):
    """Capture each normalized kernel. Use only first-order aggregation summaries."""
    device = next(net.parameters()).device
    xx = torch.from_numpy(x.reshape(-1, x.shape[-1]))
    n = x.shape[1]
    out = []
    for start in range(0, len(xx), 4096):
        a = xx[start : start + 4096].to(device)
        i = torch.arange(start, start + len(a), device=device)
        g, v = gather(graph, torch.stack((i // n, i % n), 1))
        _, w = net.pool(a, g, v, debug=True)
        valid = (v[..., 0] > 0.5).any(1)
        assert torch.allclose(
            w.sum(1), valid[:, None].expand(-1, 4).float(), atol=1.0e-5
        )
        mean = w.transpose(1, 2) @ torch.stack(
            [
                torch.expm1(g[..., 2]) * 35.0,
                g[..., 0] * 150.0,
                g[..., 1] * 150.0,
                g[..., 4] * 1000.0,
                v[..., 7],
            ],
            -1,
        )
        ess = 1.0 / (w.square().sum(1).clamp(min=1.0e-10))
        value = torch.cat([mean[:, :, :4], ess[:, :, None], mean[:, :, 4:]], 2)
        value[~valid] = float("nan")
        out.append(value.cpu().numpy())
    return np.concatenate(out).reshape(*x.shape[:2], 4, len(MESSAGES))


def feature_graph(net, f, device):
    z, h, r, q, _, _ = net
    d = local(f, z, h, r, q)
    x = features(f)
    return x, edge_tensors(d, device)


def norm_preds(key, nets, x, graph):
    use = graph if key in NEARS and key != "near_aggregate" else None
    if key == "near_other":
        use = graph if nets[0].kind in EDGE else None
    return [single(net, x, use) for net in nets]


def absolute(f, pred):
    n = pred.shape[-1]
    a = windows(f["mu"])[..., :n]
    b = windows(f["scale"])[..., :n]
    return np.maximum(0.0, a + b * pred)


def traces(net, f, models, d, device, details=None, replicates=True):
    x, g = feature_graph(net, f, device)
    values = {}
    for key, nets in models.items():
        v = norm_preds(key, nets, x, g)
        assert len(v) == len(SEEDS)
        if replicates:
            for seed, p in zip(SEEDS, v):
                yield f"{key}_s{seed}", absolute(f, p)
        avg = np.mean(v, axis=0, dtype="f4")
        yield key, absolute(f, avg)
        if key in ("near_" + d["near"][1], "long_" + d["long"][1]):
            values[key] = avg
    fields = directions(
        {**f, "features": x},
        values["near_" + d["near"][1]],
        values["long_" + d["long"][1]],
        d["cycle"],
    )
    yield "anchor", fields[0]
    for k in CARRY:
        yield "project_" + k, trajectory(fields, k, d["beta"])
    if details is not None:
        details["projection"] = fields[3].astype("f4")
        details["anchor"] = np.str_(d["cycle"])
        details["columns"] = np.asarray(MESSAGES, dtype=str)
        details["departure"] = f["bank"][:, :, 0, 0].copy()
        for tag in HEADS:
            nets = models["near_" + tag]
            if tag == "fixed":
                nets = nets[:1]
            w = np.stack([attention(m, x, g) for m in nets])
            details[tag] = np.mean(w, axis=0)
        assert np.array_equal(
            np.isfinite(details["fixed"]), np.isfinite(details["adaptive"])
        )


def issue(case, models, version, d, device):
    t = time.monotonic()
    if complete(case, "response", version):
        print("verified", case.path.name, flush=True)
        return
    meta = case.info()
    net = network(case)
    f = prepare(net)
    np.testing.assert_array_equal(meta["refs"], f["refs"])
    np.testing.assert_array_equal(meta["names"], f["stations"])
    np.testing.assert_array_equal(meta["scale"], f["scale"])
    a = Save(case, "response", version)
    extras = {}
    methods = []
    for name, result in traces(net, f, models, d, device, extras):
        assert result.shape[-1] in (7, 90)
        if name == "anchor":
            if d["cycle"] == "mean":
                daily = (f["mu"] + f["season"] + f["twelve"]) / 3.0
            else:
                daily = f[d["cycle"]]
            np.testing.assert_array_equal(windows(daily), result)
            result = daily
        methods.append(name)
        a.write(name + ".npy", result)
    assert len(methods) == len(CARRY) + 1 + len(TAGS) * (1 + len(SEEDS))
    a.write("signals.npz", extras)
    assert version == code()
    a.commit(methods=methods, chosen="project_" + d["selected"], climate=d["cycle"])
    print(case.path.name, len(methods), round(time.monotonic() - t, 2), flush=True)


def audit(case, models, d, device):
    """Reissue a sparse selection with the raw references truncated at each cutoff."""
    rng = np.random.default_rng(714 + case.year * 3 + len(case.query()))
    ids = np.sort(
        rng.choice(len(case.query()), min(7, len(case.query())), replace=False)
    )
    rows = []
    for i in (0, int(rng.integers(18, 200)), len(case.orig) - 1):
        net = network(case, i, ids)
        f = prepare(net)
        for k, p in traces(net, f, models, d, device, replicates=False):
            error = np.abs(p[0] - case.read(k)[i, ids])
            result = dict(
                panel=case.key,
                year=case.year,
                issue=i,
                model=k,
                values=error.size,
                max_mm=error.max(),
                mean_mm=error.mean(),
            )
            assert np.isfinite(error).all() and error.max() < 0.005, result
            rows.append(result)
    print(case.path.name, max(v["max_mm"] for v in rows), flush=True)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["issue", "audit", "report"])
    p.add_argument("--regions", nargs="+", choices=REGIONS, default=REGIONS)
    p.add_argument("--years", nargs="+", type=int, choices=YEARS, default=YEARS)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    torch.set_num_threads(3)
    configure(42)
    version = code()
    if args.action == "report":
        report("response", version)
    else:
        d = selection()
        models = load_models(args.device)
        rows = []
        for c in frames(args.regions, years=args.years):
            if args.action == "issue":
                issue(c, models, version, d, args.device)
            else:
                rows += audit(c, models, d, args.device)
        if tuple(args.regions) == REGIONS and tuple(args.years) == YEARS:
            if args.action == "audit":
                save_table(pd.DataFrame(rows), "response_cutoff", HERE)
            else:
                report("response", version)
