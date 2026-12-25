"""Motion probe at the archived IGRA locations. No balloon measurements.

The 6 h probe consumes only the history ending at the earlier issue.
The velocity hook stores the last pass and the ablations affect both.
"""

import argparse
import time
import numpy as np
from domain import HERE, WORK, HIST, STORE, read, dump, digest
from vertical_issue import LOCAL, LAYOUTS, SEEDS, source2019, recent

PLAN = HERE / "wind_plan.json"
OUT = STORE / "wind/issued"
INDEX = HERE / "wind_issued.json"
SCENARIOS = ("motion", "zero", "reverse")


def forecast_record(layout, seed):
    if layout == "ngl":
        return HIST / "hourly" / f"sonde_{seed}.npz", "origins"
    return LOCAL / f"control_{seed}_{layout}.npz", "times"


def select_times(archive, requested):
    pos = np.searchsorted(archive, requested)
    if np.any(pos >= len(archive)) or not np.all(archive[pos] == requested):
        raise ValueError("Missing issued hour")
    return pos


def link(layout, seed, sample, now, ahead):
    old, key = forecast_record(layout, seed)
    check = {}
    with np.load(old) as f:
        np.testing.assert_array_equal(f["ids"], sample["ids"])
        if layout == "ngl":
            np.testing.assert_array_equal(f["names"], sample["sites"])
        for lag, fresh in ((0, now), (6, ahead)):
            idx = select_times(f[key], sample["ts"] - lag)
            prev = f["p"][idx, :, lag].astype(float)
            assert np.all(np.isfinite(prev))
            q = np.quantile(np.abs(prev - fresh), [0.5, 0.95, 0.999, 1])
            check[str(lag)] = q.tolist()
    return {"old": digest(old), "abs_replay_mm": check}


def ground(sample, prior):
    if prior not in (0, 6):
        raise ValueError("Expected issue or 6 h earlier")
    times = sample["ts"] - prior
    assert times.min() >= int(sample["start"]) + 336
    assert times.max() < int(sample["start"]) + len(sample["z"])
    n = len(sample["sites"])
    return dict(sample, q=sample["q"][:n].copy(), ts=times)


def issue(model, pack, arm, size=8):
    from predict import infer
    from motion import zero, reverse

    if arm not in SCENARIOS:
        raise KeyError(arm)
    hook = None
    if arm == "motion":

        def diagnostics():
            raw = model.flow_raw
            return (65 * raw / (1 + raw.square().sum(-1, keepdim=True)).sqrt(),)

        hook = diagnostics
        action = None
    else:
        action = model.velocity.register_forward_hook(
            zero if arm == "zero" else reverse
        )
    try:
        out = infer(model, "continued", pack, bsize=size, device="cpu", hook=hook)
    finally:
        if action is not None:
            action.remove()
    if hook:
        assert (
            np.isfinite(out[1]).all()
            and np.linalg.norm(out[1], axis=-1).max() < 65.0001
        )
    return out


def create(layout, seed, weights, model, sample, test):
    tic = time.monotonic()
    if test:
        sample = dict(sample, ts=sample["ts"][:16])
    p, vl = issue(model, ground(sample, 0), "motion")
    earlier = ground(sample, 6)
    q, ve = issue(model, earlier, "motion")
    early = q[..., 6]
    check = link(layout, seed, sample, p[..., 0], early)
    variants = {}
    for arm in SCENARIOS[1:]:
        shifted = issue(model, earlier, arm)[0]
        assert (np.abs(q[..., 6] - shifted[..., 6])).mean() > 0
        variants[arm] = shifted[..., 6]
    print(layout, seed, check, round(time.monotonic() - tic, 1), flush=True)
    if test:
        # Independently capture both passes, check the shift and masking.
        import torch as t
        from predict import infer

        one = dict(earlier, ts=earlier["ts"][:1])
        logged = []
        save = model.velocity.register_forward_hook(
            lambda _, x, v: logged.append(v.detach().clone())
        )
        try:
            one_result = infer(model, "continued", one, bsize=1, device="cpu")[0]
        finally:
            save.remove()
        assert len(logged) % 2 == 0
        v = logged[-1]
        torch_v = (
            t.nn.functional.normalize(
                t.cat([v, t.ones_like(v[..., :1])], dim=-1), dim=-1
            )[..., :2]
            * 65
        )
        np.testing.assert_allclose(ve[:1], torch_v.numpy(), atol=2e-4, rtol=1e-4)
        np.testing.assert_allclose(q[:1], one_result, atol=3e-4, rtol=1e-4)
        cutoff = one["ts"][0] - int(one["start"])
        fake = one["z"].copy()
        fake[cutoff + 1 :] = 350.0
        fake[: cutoff - 336] = 400.0
        perturbed = dict(one, z=fake)
        for x, y in zip(
            issue(model, one, "motion", 1), issue(model, perturbed, "motion", 1)
        ):
            np.testing.assert_array_equal(x, y)
        model.flow = False
        try:
            same = issue(model, earlier, "motion")[0][..., 6]
        finally:
            model.flow = True
        np.testing.assert_allclose(same, variants["zero"], atol=3e-4, rtol=1e-5)
        return
    dest = OUT / f"{layout}_{seed}.npz"
    data = dict(
        ts=sample["ts"],
        sites=sample["sites"],
        v0=vl,
        v6=ve,
        p0=p[..., 0],
        motion=early,
        **variants,
    )
    if not dest.exists():
        with dest.open("xb") as stream:
            np.savez(stream, **data)
    with np.load(dest) as saved:
        for key, array in data.items():
            np.testing.assert_array_equal(saved[key], array)
    dump(
        dest.with_suffix(".json"),
        dict(
            layout=layout,
            seed=seed,
            weights=weights,
            plan=digest(PLAN),
            code=digest(HERE / "wind_issue.py"),
            predict=digest(HERE / "predict.py"),
            velocity=digest(HERE / "motion.py"),
            sources=digest(HERE / "vertical_issue.py"),
            core=digest(WORK / "core/wet_field.py"),
            shape=list(early.shape),
            data=digest(dest),
            **check,
        ),
    )


def verify(write=False):
    rows = []
    for layout in (*LAYOUTS, "ngl"):
        for seed in SEEDS:
            dest = OUT / f"{layout}_{seed}.npz"
            row = read(dest.with_suffix(".json"))
            assert row["layout"] == layout and row["seed"] == seed
            assert row["plan"] == digest(PLAN) and row["data"] == digest(dest)
            assert row["old"] == digest(forecast_record(layout, seed)[0])
            for field, src in [
                ("code", "wind_issue"),
                ("predict", "predict"),
                ("velocity", "motion"),
                ("sources", "vertical_issue"),
            ]:
                assert row[field] == digest(HERE / (src + ".py"))
            assert row["core"] == digest(WORK / "core/wet_field.py")
            assert (
                row["weights"]
                == read(STORE / "vertical/issued" / f"{layout}_continued_{seed}.json")[
                    "weights"
                ]
            )
            with np.load(dest) as f:
                shape = (5844, 19) if layout == "ngl" else (858, 10)
                assert tuple(row["shape"]) == shape
                for tag in ("p0", *SCENARIOS, "v0", "v6"):
                    a = f[tag]
                    assert a.shape == (shape + (2,) if tag.startswith("v") else shape)
                    assert np.isfinite(a).all()
                assert np.all(np.diff(f["ts"]) > 0) and len(set(f["sites"])) == shape[1]
            assert all(
                q[2] < 0.2 and q[3] < 1.0 for q in row["abs_replay_mm"].values()
            ), row
            rows.append(row)
    if write:
        dump(INDEX, rows)
    assert read(INDEX) == rows
    return digest(INDEX)


def run(seed, test):
    from predict import load
    import torch

    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    model, weights = load("continued", seed, device="cpu")
    assert model.flow and model.mode == "blind"
    for layout, pack in [*source2019(), *recent()]:
        if test and layout not in (LAYOUTS[0], "ngl"):
            continue
        rec = OUT / f"{layout}_{seed}.json"
        if rec.exists() and not test:
            assert read(rec)["data"] == digest(rec.with_suffix(".npz"))
            continue
        create(layout, seed, weights, model, pack, test)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.seed:
        run(args.seed, args.test)
    else:
        print(verify(write=True))
