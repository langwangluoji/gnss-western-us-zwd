"""Paired 2019 spatial holes. The caller supplies a fitted eval-mode model."""

import hashlib
from pathlib import Path
import re
import sys

from scores import HERE, WORK, CONTRACT, DATA, SEEDS, ENDPOINTS, direct, digest, dump, read, table
import numpy as np
import pandas as pd
import torch


def masks(g, q, groups):
    """All registered queries in each 200 km cell define one reference mask."""
    query = q[:, :2].astype(float) * 1000
    source = g[:, :2].astype(float) * 1000
    cells, owner = np.unique(np.floor(query / 200).astype(int), axis=0, return_inverse=True)
    near = np.linalg.norm(query[:, None] - source, axis=-1) < 100
    owner = owner.ravel()
    keep = [~np.isin(groups, groups[near[owner == b].any(0)]) for b in range(len(cells))]
    return cells, owner, np.stack(keep)


def available(x, active):
    """[cell, issue] with at least one finite report in a retained history."""
    return active @ np.isfinite(x).any(-1).T


@torch.inference_mode()
def predict(model, ts, x, g, q, owner, active, ok):
    """One intact run, then one run per cell. Keep all station slots."""
    device = next(model.parameters()).device
    xt, gt, qt = [torch.as_tensor(a, dtype=torch.float32, device=device) for a in (x, g, q)]
    hours = torch.as_tensor(ts, device=device, dtype=torch.long)
    pred = np.full((2, len(ts), len(q), 7), np.nan, dtype=np.float32)

    def fill(arm, sites, keep, valid):
        use = torch.as_tensor(keep, device=device)
        queries = qt[torch.as_tensor(sites, device=device)]
        step = 6 if arm == 0 else 12
        ids = np.flatnonzero(valid)
        for start in range(0, len(ids), step):
            idx = ids[start : start + step]
            rows = torch.as_tensor(idx, device=device)
            hist = xt[rows].masked_fill(~use[:, None], torch.nan)
            args = (
                hist,
                gt.expand(len(idx), -1, -1),
                queries.expand(len(idx), -1, -1),
                use.expand(len(idx), -1),
                hours[rows],
            )
            value = model(*args)[0] * 45 + 80
            pred[arm, idx[:, None], sites] = value.cpu().numpy()

    fill(0, np.arange(len(q)), np.ones(len(g), bool), ok.any(0))
    for b, keep in enumerate(active):
        fill(1, np.flatnonzero(owner == b), keep, ok[b])
    pred[0, ~ok[owner].T] = np.nan
    if not np.all(np.isfinite(pred) == ok[owner].T[..., None]):
        raise ValueError("Nonfinite forecast on an eligible cell")
    return pred


def panels():
    cfg = read(CONTRACT)
    split = cfg["split"]
    assert len(cfg["origins"]) == 180
    ts = np.asarray(cfg["origins"])[cfg["monitor_indices"]]
    assert len(ts) == len(np.unique(ts)) == 48 and ts.min() >= 429528 and ts.max() + 6 < 438288
    hours = np.load(DATA / "hours.npy")
    assert np.all(np.diff(hours) == 1) and max(hours[0], 403224) <= ts.min() - 336
    assert ts.max() + 6 <= hours[-1] < 438288
    end = ts - hours[0]
    with np.load(DATA / "geometry.npz") as geo:
        g, q, groups = geo["train"], geo["dev"], geo["train_groups"]
        meta = pd.read_csv(DATA / "split.csv", dtype={"station": str})
        dev = meta.loc[meta.role == "dev"]
        np.testing.assert_array_equal(geo["dev_ids"], dev.station)
        np.testing.assert_array_equal(geo["train_ids"], meta.loc[meta.role == "train", "station"])
        assert len(q) == 223 and set(dev.physical_group).isdisjoint(groups[split["fit"]])
        assert len(split["fit"]) == 908 and len(np.unique(groups[split["fit"]])) == 891
    raw = np.load(DATA / "train.npy", mmap_mode="r")
    target = np.load(DATA / "dev.npy", mmap_mode="r")[end[:, None] + np.arange(7), :, 0]
    layouts = {k: v for k, v in split["layouts"].items() if k.endswith("_0.2")}
    assert len(layouts) == 3
    for layout, ids in layouts.items():
        ids = np.asarray(ids)
        assert len(ids) == len(np.unique(ids)) == 182 and np.isin(ids, split["fit"]).all()
        x = raw[end[:, None, None] + np.arange(-336, 1), ids[None, :, None], 0]
        yield layout, ts, x, g[ids], q, groups[ids], target.transpose(0, 2, 1)


def fingerprint(*arrays):
    stamp = hashlib.sha256()
    for a in arrays:
        stamp.update(repr((a.shape, str(a.dtype))).encode())
        stamp.update(np.ascontiguousarray(a))
    return stamp.hexdigest()


def model_stamp(model):
    """Include the generated core, model-specific definitions and execution precision."""
    device = next(model.parameters()).device.type
    stamp = [type(model).__name__, device, str(torch.__version__)]
    if device == "cuda":
        stamp.extend([torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32])
    for name in sorted({cls.__module__ for cls in type(model).mro()} | {"direction"}):
        module = sys.modules.get(name)
        if name.startswith("torch.") or not getattr(module, "__file__", None):
            continue
        stamp.extend([name, digest(module.__file__), getattr(module, "core_sha256", None)])
    return fingerprint(
        np.frombuffer(repr(stamp).encode(), dtype=np.uint8),
        *(v.detach().cpu().numpy() for v in model.state_dict().values()),
    )


def cached(path, key, model, args):
    """Commit only completed layouts. Check the scorer, panel and weight hashes."""
    if path.exists():
        with np.load(path) as packet:
            if str(packet["key"]) != key:
                raise ValueError(f"Changed inputs for {path.name}")
            return packet["pred"]
    pred = predict(model, *args)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, pred=pred, key=key)
    tmp.replace(path)
    return pred


def run(tags, out, build):
    out = Path(out).resolve()
    if not (out.is_relative_to(WORK.resolve()) or out.is_relative_to(HERE)):
        raise ValueError("Choose a new study output directory")
    if "111" not in tags or any(not re.fullmatch(r"[a-zA-Z0-9_-]+", tag) for tag in tags):
        raise ValueError("Expected model names including 111")
    program = digest(Path(__file__))
    support, layouts, rows, hashes = [], [], [], {}
    for layout, ts, x, g, q, groups, y in panels():
        cells, owner, active = masks(g, q, groups)
        ok = available(x, active)
        recent = available(x[..., -168:], active)
        for b, (ix, iy) in enumerate(cells):
            support.append(
                dict(
                    layout=layout,
                    cell_x=ix,
                    cell_y=iy,
                    queries=(owner == b).sum(),
                    removed=(~active[b]).sum(),
                    skipped=(~ok[b]).sum(),
                    no_recent=(~recent[b]).sum(),
                )
            )
        hashes[layout] = fingerprint(ts, x, g, q, groups, y)
        layouts.append((layout, (ts, x, g, q, owner, active, ok), y))
    for tag in dict.fromkeys(tags):
        for seed in SEEDS:
            model = build(tag, seed)
            assert not model.training
            name = f"{tag}_{seed}"
            hashes[name] = model_stamp(model)
            for layout, args, y in layouts:
                key = program + hashes[layout] + hashes[name]
                path = WORK / "holes" / name / f"{layout}.npz"
                pred = cached(path, key, model, args)
                owner, _, ok = args[-3:]
                assert pred.shape == (2, *y.shape)
                assert np.all(np.isfinite(pred) == ok[owner].T[..., None])
                scores = direct(pred.astype(float) - y)
                for mask, v in zip(("intact", "hole"), scores):
                    rows.append(
                        dict(
                            model=tag,
                            seed=seed,
                            layout=layout,
                            mask=mask,
                            **dict(zip(ENDPOINTS, v)),
                        )
                    )
                print("hole", name, layout, scores[:, 0], flush=True)
            del model

    frame = pd.DataFrame(rows)
    means = frame.groupby(["model", "mask"])[ENDPOINTS].mean()
    for key in ("now", "future"):
        value = means[key].unstack()
        means[key + "_vs_111"] = (value - value.loc["111"]).stack()
        means[key + "_vs_intact"] = value.sub(value.intact, axis=0).stack()
    table(out / "hole_support.csv", pd.DataFrame(support))
    table(out / "hole_members.csv", frame)
    table(out / "hole_means.csv", means.reset_index())
    dump(
        out / "holes.json",
        dict(
            program=program,
            inputs=hashes,
            contract=digest(CONTRACT),
            seeds=list(SEEDS),
            torch=str(torch.__version__),
            issues=len(ts),
            references=len(g),
            queries=len(q),
            skipped=int(sum(r["skipped"] for r in support)),
            rule="200 km projected cells. Drop whole source groups within <100 km of any registered "
            "query in the cell, at all 337 hours. Skip both scores without retained history. "
            "no_recent counts cell-issues without a report in the latest 168 hours.",
            score="2019 monitor. Station RMSE in mm, then equal sites, layouts and seeds. "
            "Future averages leads 1-6. Differences are model minus 111 and mask minus intact.",
        ),
    )
