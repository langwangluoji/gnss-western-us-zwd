"""Direction and speed exchange with all reference dates inside the fixed input.

The two settings C and D use 313 possible reports. The original two-pass
predictor still consumes the same 337 hours in all five forecast evaluations.
"""

from pathlib import Path
import numpy as np
from domain import HERE, STORE, WORK, HIST, H, digest, inputs, read
from vertical_issue import recent, SEEDS
from wind_issue import OUT as WIND, ground

PLAN = HERE / "velocity_age_plan.json"
INDEX = HERE / "velocity_age_issued.json"
HOME = STORE / "velocity_age"
PANELS = ("balloon", "spatial")
SCENARIOS = ("F", "CC", "CD", "DC", "DD")
FAMILY = ("total", "direction", "speed", "interaction")
CONTEXT = 337
DELAY = 24
KEEP = CONTEXT - DELAY


def contrasts(scores):
    """Positive total, direction and speed indicate benefit of newer data."""
    f, cc, cd, dc, dd = [scores[k] for k in SCENARIOS]
    out = dict(
        **scores,
        total=dd - cc,
        direction=(dd - cd + dc - cc) / 2,
        speed=(dd - dc + cd - cc) / 2,
        interaction=dd - cd - dc + cc,
        shortened=cc - f,
        direction_if_current_speed=dc - cc,
        direction_if_old_speed=dd - cd,
        speed_if_current_direction=cd - cc,
        speed_if_old_direction=dd - dc,
    )
    np.testing.assert_allclose(
        out["direction"] + out["speed"], out["total"], atol=2e-10
    )
    return out


def section(k):
    if k not in ("C", "D"):
        raise KeyError(k)
    return (DELAY, CONTEXT, 0) if k == "C" else (0, KEEP, DELAY)


def interchange(d, s):
    """Physical vector with direction d and speed of s, fallback to s for zero d."""
    direction = np.linalg.norm(d, axis=-1, keepdims=True)
    speed = np.linalg.norm(s, axis=-1, keepdims=True)
    return np.where(
        direction > 0, d * (speed / np.where(direction > 0, direction, 1)), s
    )


def physical(r):
    return 65 * r / np.sqrt(1 + np.square(r).sum(-1, keepdims=True))


def case(panel):
    if panel == "balloon":
        sample = ground(next(recent())[1], 6)
        return dict(sample, names=sample["sites"])
    if panel == "spatial":
        return inputs()
    raise KeyError(panel)


def archive(panel, seed):
    if panel == "balloon":
        return WIND / f"ngl_{seed}.npz"
    if panel == "spatial":
        return STORE / "predicted" / f"continued_{seed}.npz"
    raise KeyError(panel)


def path(panel, seed):
    return HOME / f"{panel}_{seed}.npz"


def recipe(panel, seed):
    files = [
        PLAN,
        HERE / "velocity_age.py",
        HERE / "velocity_age_issue.py",
        HERE / "domain.py",
        HERE / "wind_issue.py",
        HERE / "predict.py",
        HERE / "vertical_issue.py",
        WORK / "core/wet_field.py",
    ]
    files += (
        [HERE / "wind_issued.json", H / "sonde_sites.csv"]
        if panel == "balloon"
        else [HERE / "reference_snapshot.json", HERE / "queries.csv"]
    )
    source = (
        HIST / "series/references.npz"
        if panel == "balloon"
        else STORE / "references.npz"
    )
    ref = archive(panel, seed)
    if panel == "balloon":
        record = next(
            x
            for x in read(HERE / "wind_issued.json")
            if x["layout"] == "ngl" and x["seed"] == seed
        )
        assert record["data"] == digest(ref)
    return dict(
        panel=panel,
        seed=seed,
        backend="cpu",
        batch=8,
        code={Path(p).name: digest(p) for p in files},
        input=digest(source),
        original=digest(ref),
        weights=digest(WORK.parent / f"v56_transport/control_{seed}/final.pt"),
    )


def check(panel, seed, sample):
    f = path(panel, seed)
    record = read(f.with_suffix(".json"))
    assert record["recipe"] == recipe(panel, seed) and record["file"] == digest(f)
    shape = (len(sample["ts"]), len(sample["q"]))
    assert shape == ((5844, 19) if panel == "balloon" else (2676, 150))
    with np.load(f) as a:
        np.testing.assert_array_equal(a["ts"], sample["ts"])
        np.testing.assert_array_equal(a["names"], sample["names"])
        assert set(a.files) == {"names", "ts", "C", "D", *SCENARIOS}
        for key in ("C", "D"):
            v = a[key]
            assert v.shape == shape + (2, 2) and np.isfinite(v).all()
            assert np.max(np.linalg.norm(v, axis=-1)) <= 65.001
            assert int((np.linalg.norm(v, axis=-1) == 0).sum()) == record["zero"][key]
        for key in SCENARIOS:
            y = a[key]
            assert y.shape == shape + (7,) and np.isfinite(y).all()
        assert record["replay"][-1] < 1 and record["replay"][2] < 0.2
        if panel == "balloon":
            with np.load(archive(panel, seed)) as old:
                np.testing.assert_array_equal(a["ts"] + 6, old["ts"])
                np.testing.assert_array_equal(a["names"], old["sites"])
                np.testing.assert_allclose(
                    a["F"][..., 6], old["motion"], atol=0.0002, rtol=1e-5
                )
        for tag in ("CD", "DC", "DD"):
            assert np.mean(abs(a[tag][..., 6] - a["CC"][..., 6])) > 0
    return record


def evidence(inventory=False, writing=False):
    if not INDEX.is_file() and inventory:
        return {"pending": INDEX.name}
    rows = []
    for group in PANELS:
        sample = case(group)
        for seed in SEEDS:
            rows.append(check(group, seed, sample))
    if writing:
        from domain import dump

        dump(INDEX, rows)
    assert read(INDEX) == rows
    return dict(index=digest(INDEX), inputs=len(rows), plan=digest(PLAN))
