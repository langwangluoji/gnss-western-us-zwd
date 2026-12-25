"""Matched geographical holdouts with a fixed separation buffer on fitting sites."""

import sys
import time
from pathlib import Path

import pandas as pd
from experiment import (
    N,
    SEEDS,
    OUT,
    Experiment,
    groups,
    geom,
    sp,
    t,
    tr,
    j,
    sha,
    write,
    np,
    provenance,
)
from domain import GF, HERE, read, dump
from inductive import Geographic

DEST = OUT / "geography"
REGIONS = ("mixed", "south", "north")
TAGS = ("full_raw", "full_relative") + tuple(
    s + "_" + m for s in REGIONS for m in ("absolute", "relative")
)


def groups_for(seed):
    df = pd.read_csv(GF / "data_v1/split.csv", dtype={"station": str})
    df = df[df.role.eq("train")].reset_index(drop=True)
    np.testing.assert_array_equal(df.station, geom["train_ids"])
    np.testing.assert_array_equal(df.physical_group, groups)
    fit = df.iloc[sp["fit"]]
    stats = fit.groupby("physical_group").lat.agg(["min", "max"])
    rank = np.random.default_rng(seed + 2500).permutation(stats.index)
    n = 360
    table = fit.drop_duplicates("physical_group").copy()
    table["orig"] = table.index
    table = table.set_index("physical_group")
    pools = {}
    for name, eligible in (
        ("mixed", np.ones(len(stats), bool)),
        ("south", stats["max"] <= 37.25),
        ("north", stats["min"] >= 38.25),
    ):
        chosen = rank[np.isin(rank, stats.index[eligible])][:n]
        assert len(chosen) == n
        ix = table.loc[chosen, "orig"].values
        assert len(set(groups[ix])) == n
        pools[name] = ix
    assert not set(groups[pools["north"]]) & set(groups[pools["south"]])
    return pools, df


def sample(seed, region, steps=N):
    pools, df = groups_for(seed)
    pool = pools[region]
    with np.load(GF / f"refinement_v4_backbone/samples_{seed}.npz") as buf:
        size = buf["context"][: steps * 2].sum(1)
        issue, hole, where = [
            buf[k][: steps * 2] for k in ("issues", "hole_apply", "hole_query")
        ]
    assert issue.min() >= 403224 + 167 and issue.max() + 6 < 429528
    ids = np.zeros((2 * steps, 273), dtype=np.int32)
    mask = np.zeros_like(ids, bool)
    target = np.empty((2 * steps, 64), dtype=np.int32)
    rng = np.random.default_rng(seed + 25000)
    xy = geom["train"][:, :2]
    for i, n in enumerate(size):
        count = 91 if n < 150 else (182 if n < 300 else 273)
        p = pool[rng.permutation(len(pool))]
        target[i] = p[:64]
        s = p[64 : 64 + count]
        if hole[i]:
            outside = np.linalg.norm(xy[s] - xy[target[i, where[i]]], axis=1) >= 0.1
            if outside.any():
                s = s[outside]
        ids[i, : len(s)] = s
        # Never load any other station into a padding slot.
        ids[i, len(s) :] = s[0]
        mask[i, : len(s)] = True
    for k in range(0, len(ids), 256):
        sl = slice(k, k + 256)
        assert not (groups[ids[sl, :, None]] == groups[target[sl, None, :]]).any()
    assert np.isin(ids, pool).all() and np.isin(target, pool).all()
    info = dict(
        seed=seed,
        region=region,
        groups=len(pool),
        lo=float(df.lat.iloc[pool].min()),
        hi=float(df.lat.iloc[pool].max()),
        stations=df.station.iloc[pool].to_list(),
        references=np.quantile(mask.sum(1), [0, 0.25, 0.5, 0.75, 1]).tolist(),
        first_hour=int(issue.min()),
        last_label=int(issue.max()) + 6,
    )
    return [
        j.gpu(x.reshape(steps, 2, *x.shape[1:])) for x in (ids, mask, target, issue)
    ], info


def check():
    args, y = j.obs.batch(*(x[0] for x in tr.schedule(17, 8)))
    t.manual_seed(17)
    original = Experiment("111").cuda()
    p, level, par = original(*args)
    x, g, q, m, h, _ = args
    offset = g.new_tensor([0.55, -0.24, 0, 0, 0, 0, 0, 0])
    for mode in ("absolute", "raw", "relative"):
        t.manual_seed(17)
        other = Geographic("full_" + mode).cuda()
        assert all(
            t.equal(a, other.state_dict()[k]) for k, a in original.state_dict().items()
        )
        output, base, cov = other(*args)
        if mode == "absolute":
            for a, b in zip((p, level, *par), (output, base, *cov)):
                t.testing.assert_close(a, b, rtol=0, atol=0)
        else:
            assert float((p - output).abs().max().detach()) > 1e-6
        loss = tr.composite(output, cov, y, q) + other.penalty + output.square().mean()
        loss.backward()
        assert all(
            a.grad is None or t.isfinite(a.grad).all() for a in other.parameters()
        )
        with t.no_grad():
            translated = other(x, g + offset, q + offset, m, h)[0]
            d = (translated - output).abs().max().item() * 45
            print(mode, "maximum shift in mm", d, flush=True)
            if mode == "relative":
                assert d < 0.01
            else:
                assert d > 0.01
    for seed in SEEDS:
        for region in REGIONS:
            _, info = sample(seed, region, 32)
            print(seed, region, info["lo"], info["hi"])


def main():
    files = provenance()
    for f in [
        "geographic_train.py",
        "inductive.py",
        "domain.py",
        "portable.py",
        "geographic_plan.json",
        "attention_model.py",
    ]:
        files[(HERE / f).relative_to(Path.cwd()).as_posix()] = sha(HERE / f)
    files["export_sha256"] = sha(OUT / "core/wet_field.py")
    DEST.mkdir(exist_ok=True)
    dump(
        DEST / "lock.json",
        dict(inputs=files, seeds=SEEDS, tags=TAGS, steps=N, torch=str(t.__version__)),
    )
    tr.Memory = Geographic
    tr.out = DEST
    for region in ("full", *REGIONS):
        for seed in SEEDS:
            todo = [
                v
                for v in TAGS
                if v.startswith(region)
                and not (DEST / f"{v}_{seed}/receipt.json").is_file()
            ]
            if not todo:
                continue
            if region == "full":
                plan = tr.schedule(seed, N)
            else:
                plan, info = sample(seed, region)
                dump(DEST / f"pool_{region}_{seed}.json", info)
            for tag in todo:
                dest = DEST / f"{tag}_{seed}"
                start = time.monotonic()
                if not (dest / "done").exists():
                    tr.train(seed, tag, plan)
                assert read(DEST / "lock.json")["steps"] == N
                write(
                    dest / "receipt.json",
                    dict(
                        arm=tag,
                        seed=seed,
                        steps=N,
                        seconds=time.monotonic() - start,
                        lock=sha(DEST / "lock.json"),
                        weights=sha(dest / "final.pt"),
                        dev=sha(dest / "errors.npz"),
                        curve=sha(dest / "log.jsonl"),
                    ),
                )
                t.cuda.empty_cache()
            del plan


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        check()
    elif sys.argv[1:] == ["train"]:
        check()
        main()
    else:
        raise SystemExit("Use check or train.")
