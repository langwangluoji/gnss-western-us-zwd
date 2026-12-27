"""Score one new reference hour at common valid times t through t+5."""

from scores import (
    HERE,
    FIELD,
    WORK,
    CONTRACT,
    DATA,
    SEEDS,
    Blocks,
    stats,
    digest,
    dump,
    read,
    table,
)
from resampling import time_sum
from gain import Increment, condition
from reuse import Cached111
from validate_field import build, BASE
from holes import fingerprint
import numpy as np
import pandas as pd
import torch as t

OUT = HERE / "results_C"
LEADS = ["now", "h1", "h2", "h3", "h4", "h5", "future"]
DIAGNOSTIC = ("cov111", "covC", "learned")


def pollute(report):
    valid = report.isfinite()
    return report + 40 * (valid & (valid.long().cumsum(-1) == 1))


@t.inference_mode()
def issue(nets, x, g, q, now):
    """No labels. x spans 337 bins ending at t. Return mm at t,...,t+5."""
    full, cached, inc = nets
    active = t.ones_like(x[..., 0], dtype=t.bool)
    history, report = x[..., :-1], x[..., -1]
    old = t.cat([t.full_like(x[..., :1], t.nan), history], dim=-1)
    p, _, (s, _, f) = full(old, g, t.cat([q, g], dim=1), active, now - 1)
    n = q.shape[1]
    prior = p[:, :n, 1:]
    fresh = full(x, g, q, active, now)[0][..., :6]
    cached(old, g, q, active, now - 1)
    rolled = cached(x, g, q, active, now, reuse=True)[0][..., :6]
    t.testing.assert_close(rolled, fresh, atol=0, rtol=0)
    packet = inc.cache(history, g, q, active, now)
    out = dict(prior111=prior, fresh=fresh, cached=rolled, priorC=packet[0][..., 1:])
    for suffix, obs in (("", report), ("_bad", pollute(report))):
        valid = obs.isfinite()
        innovation = ((obs.nan_to_num() - 80) / 45 - p[:, n:, 1]) * valid
        shift = condition(
            (s[:, :n, 1:], f[:, :n, 1:]), (s[:, n:, 1], f[:, n:, 1]), innovation, valid
        )
        out["cov111" + suffix] = prior + shift
        learned, cov, _ = inc.assimilate(packet, obs)
        out["covC" + suffix] = cov
        out["learned" + suffix] = learned
    return {k: v * 45 + 80 for k, v in out.items()}


def panels():
    cfg = read(CONTRACT)
    ts = np.asarray(cfg["origins"], dtype="i8")
    hours = np.load(DATA / "hours.npy")
    assert len(np.unique(ts)) == len(ts) == 180 and ts.min() >= 429528 and ts.max() + 5 < 438288
    assert np.all(np.diff(hours) == 1) and ts.max() + 5 <= hours[-1] < 438288
    assert ts.min() - 336 >= max(403224, hours[0])
    end = ts - hours[0]
    split = cfg["split"]
    layouts = {k: v for k, v in split["layouts"].items() if k.endswith("_0.2")}
    assert len(layouts) == 3
    with np.load(DATA / "geometry.npz") as geo:
        q, g = geo["dev"], geo["train"]
        meta = pd.read_csv(DATA / "split.csv", dtype={"station": str})
        dev = meta.loc[meta.role == "dev"]
        np.testing.assert_array_equal(geo["dev_ids"], dev.station)
        np.testing.assert_array_equal(geo["train_ids"], meta.loc[meta.role == "train", "station"])
        assert len(q) == 223 and set(dev.physical_group).isdisjoint(
            geo["train_groups"][split["fit"]]
        )
    z = np.load(DATA / "train.npy", mmap_mode="r")
    y = np.load(DATA / "dev.npy", mmap_mode="r")[end[:, None] + np.arange(6), :, 0]
    for layout, ids in layouts.items():
        ids = np.asarray(ids)
        assert len(ids) == len(np.unique(ids)) == 182 and np.isin(ids, split["fit"]).all()
        x = z[end[:, None, None] + np.arange(-336, 1), ids[None, :, None], 0]
        yield layout, ts, x, g[ids], q, y.transpose(0, 2, 1).astype(float)


def macro(error):
    n = np.isfinite(error).sum(0)
    rms = np.sqrt(np.nansum(error**2, axis=0) / np.where(n, n, np.nan))
    v = np.nanmean(rms, axis=0)
    return np.r_[v, v[1:].mean()]


def bootstrap(error, block):
    """Crossed 14-day and 200 km multiplicities. Recompute each station RMSE."""
    result = []
    for e in error.transpose(2, 0, 1):
        count = block.B @ time_sum(np.isfinite(e), block.t)
        ss = block.B @ time_sum(np.nan_to_num(e) ** 2, block.t)
        w = block.station * (count > 0)
        result.append((w * np.sqrt(ss / np.maximum(1, count))).sum(1) / w.sum(1))
    return np.column_stack([result[0], np.mean(result[1:], axis=0)])


def intervals(delta):
    names = ["now", "future"]
    frame = stats(pd.DataFrame(delta, columns=names), simultaneous=names)
    # One-sided upper confidence limit from the largest standardized shortfall.
    pivot = (delta[0] - delta[1:]) / frame.se.to_numpy()
    frame["upper95"] = frame.estimate + frame.se * np.quantile(pivot.max(1), 0.95)
    return frame


def predict(nets, ts, x, g, q):
    device = next(nets[0].parameters()).device
    g, q = [t.as_tensor(a, dtype=t.float32, device=device) for a in (g, q)]
    values = []
    for i in range(0, len(ts), 6):
        tick = t.as_tensor(ts[i : i + 6], device=device)
        history = t.as_tensor(x[i : i + 6], device=device, dtype=t.float32)
        p = issue(nets, history, g.expand(len(tick), -1, -1), q.expand(len(tick), -1, -1), tick)
        values.append(t.stack(list(p.values())).cpu().numpy())
    result = np.concatenate(values, axis=1)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite development predictions")
    return dict(zip(p, result))


def run():
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32 = True
    lock = WORK / "lock_C.json"
    spec = read(lock)
    assert all(digest(HERE / k) == v for k, v in spec["code"].items())
    assert spec["replay"] == digest(WORK / "replay.json")
    data = list(panels())
    _, ts, _, _, q, y = data[0]
    blocks = Blocks(ts, q, days=14, km=200, draws=4096)
    rows, shifts, changes, hashes = [], [], [], {}
    contaminated = {k: int(np.isfinite(x[..., -1]).any(-1).sum()) for k, _, x, _, _, _ in data}
    for seed in SEEDS:
        full = build("111", seed)
        cached = Cached111().cuda().eval()
        cached.load_state_dict(full.state_dict())
        inc = Increment().cuda().eval()
        file = WORK / f"increment_{seed}/final.pt"
        rec = read(file.with_name("receipt.json"))
        assert rec["seed"] == seed and rec["steps"] == 26000
        assert rec["lock"] == digest(lock) and rec["weights"] == digest(file)
        inc.load_state_dict(t.load(file, map_location="cpu", weights_only=True))
        hashes[f"increment_{seed}"] = digest(file)
        hashes[f"111_{seed}"] = digest(BASE / f"111_{seed}/final.pt")
        for layout, ts, x, g, q, y in data:
            hashes[layout] = fingerprint(ts, x, g, q, y)
            pred = predict((full, cached, inc), ts, x, g, q)
            error = {k: a - y for k, a in pred.items()}
            scores = {k: macro(e) for k, e in error.items()}
            delta = bootstrap(error["learned"], blocks) - bootstrap(error["fresh"], blocks)
            np.testing.assert_allclose(delta[0], (scores["learned"] - scores["fresh"])[[0, -1]])
            changes.append(delta)
            for tag, v in scores.items():
                key = dict(model=tag, seed=seed, layout=layout)
                if tag in DIAGNOSTIC:
                    bad = tag + "_bad"
                    for metric, values in [
                        ("rmse_change", scores[bad] - v),
                        ("response_rms", macro(error[bad] - error[tag])),
                    ]:
                        shifts.append(dict(**key, metric=metric, **dict(zip(LEADS, values))))
                if not tag.endswith("_bad"):
                    rows.append(dict(**key, **dict(zip(LEADS, v))))
            print("update", seed, layout, delta[0], flush=True)
        del full, cached, inc
    members = pd.DataFrame(rows)
    means = members.groupby("model")[LEADS].mean()
    for k in ("now", "future"):
        means[k + "_vs_fresh"] = means[k] - means.loc["fresh", k]
        for seed in SEEDS:
            means[f"{k}{seed}"] = members[members.seed == seed].groupby("model")[k].mean()
    ci = intervals(np.mean(changes, axis=0))
    print(means.to_string(), ci.to_string(), sep="\n")
    for name, frame in (
        ("members", members),
        ("means", means.reset_index()),
        ("ci", ci),
        ("pollution", pd.DataFrame(shifts)),
    ):
        table(OUT / f"update_{name}.csv", frame)
    dump(
        OUT / "update_checks.json",
        dict(
            inputs=hashes,
            contract=digest(CONTRACT),
            blocks=blocks.records(),
            cache_exact=True,
            contaminated_per_layout=contaminated,
            resampling=digest(FIELD / "resampling.py"),
            sources={
                p: digest(HERE / p)
                for p in (
                    "score_update.py",
                    "update_plan.json",
                    "gain.py",
                    "reuse.py",
                    "validate_field.py",
                )
            },
            torch=str(t.__version__),
            device=t.cuda.get_device_name(),
            seeds=list(SEEDS),
            records=np.isfinite(y).sum((0, 1)).tolist(),
            sites=np.isfinite(y).any(0).sum(0).tolist(),
            score="Station-macro RMSE in mm, 2019 t to t+5. Future averages +1 to +5. Equal layouts and seeds.",
            contrast="Learned minus fresh. Two-sided max-|t| simultaneous 95% intervals. "
            "upper95 is the one-sided simultaneous 95% upper confidence bound.",
            pollution="Add 40 mm to first finite report in layout order per issue. RMSE change = "
            "perturbed minus clean. Response RMS is the station-macro prediction shift on matched records.",
        ),
    )


if __name__ == "__main__":
    run()
