"""Prediction names and inputs independent of the target observation reader."""

import numpy as np
from domain import STORE, WORK, GF, digest, read
from resampling import FACTORIAL, simple_effects
from geostatistics import FILE, MODELS
from ties import BASE as ALTERNATIVES

SEEDS = (17, 42)
SECOND = ("still", "terrain", "short", "delta", "inject", "marginal")
PATHS = ("delta_off", "local_off", "cap168", "cap336", "shared_gate")
COLUMNS = ("column_fixed", "column_adaptive")
REGIONS = ("mixed", "south", "north")
RULES = ("absolute", "relative")
DIRECTIONAL = tuple(f"{k}_{r}" for k in REGIONS for r in RULES)
GEO = ("full_raw", "full_relative") + DIRECTIONAL
LADDER = ("base", "temporal", "aux", "graph")
ADAPTERS = ("cnn", "patch", "stgcn", "wave")
TRAINED = FACTORIAL + SECOND + ("attention",) + GEO + PATHS + COLUMNS
MOTION = ("motion_zero", "motion_flip", "motion_rotate")
MAIN = ADAPTERS + LADDER + ("continued",) + TRAINED + ("trees", "merged") + MOTION
FIXED = MODELS + ("kriging_stable", "kriging_merge", "idw_merge")
COMBINED = tuple(f"{loc}_{r}" for loc in ("same", "opposite") for r in RULES)
PRED = STORE / "predicted"
ALL = FIXED + MAIN + COMBINED
COHORTS = ("all", "south", "north")
DEVS = LADDER + TRAINED + ("trees",)
RESTRICTED = (
    "111",
    "full_relative",
    *DIRECTIONAL,
    *COMBINED,
    "continued",
    "kriging",
    "attention",
    "trees",
)
FOCUS = ("111", "continued", "attention", "trees", "wave", "kriging", "idw")


def contrasts():
    pairs = [
        ("111", k)
        for k in (
            "kriging",
            "wave",
            "attention",
            "trees",
            "idw",
            "stgcn",
            "cnn",
            "patch",
            "base",
        )
    ]
    pairs += simple_effects() + [("111", k) for k in (*SECOND, *PATHS, "full_raw")]
    pairs += [("continued", k) for k in MOTION]
    pairs += [
        ("column_fixed", "111"),
        ("column_adaptive", "111"),
        ("column_adaptive", "column_fixed"),
        ("column_fixed", "110"),
        ("column_adaptive", "full_raw"),
        ("delta_off", "delta"),
        ("110", "full_raw"),
        ("111", "graph"),
        ("graph", "aux"),
        ("aux", "temporal"),
        ("temporal", "base"),
        ("continued", "111"),
        ("continued", "kriging"),
        ("continued", "attention"),
        ("continued", "trees"),
        ("attention", "kriging"),
        ("trees", "kriging"),
        ("merged", "continued"),
        ("kriging_merge", "kriging"),
        ("kriging_stable", "kriging"),
        ("idw_merge", "idw"),
        ("kriging", "kriging_raw"),
        ("idw", "idw_raw"),
        ("full_relative", "111"),
    ]
    for k in (*REGIONS, "same", "opposite"):
        pairs.append((k + "_relative", k + "_absolute"))
    for r in RULES:
        for k in ("same", "opposite"):
            pairs.append((k + "_" + r, "mixed_" + r))
        pairs.extend(
            [
                ("opposite_" + r, "same_" + r),
                ("mixed_" + r, "111" if r == "absolute" else "full_relative"),
            ]
        )
    return list(dict.fromkeys(pairs))


def fit_directory(name, seed):
    if name in LADDER:
        return GF / (
            f"v40_evolution/blind_{seed}"
            if name == "base"
            else f"v48_joint/{name}_{seed}"
        )
    if name == "trees":
        return STORE / "trees" / str(seed)
    if name in FACTORIAL + SECOND:
        group = "fit"
    elif name in PATHS:
        group = "pathway"
    elif name in COLUMNS:
        group = "column"
    elif name in GEO:
        group = "geography"
    elif name == "attention":
        group = "attention"
    else:
        raise KeyError(name)
    return WORK / group / f"{name}_{seed}"


def areas(lat):
    north = lat >= 37.75
    return [np.ones_like(north, dtype=bool), ~north, north]


def composite(tag, lat):
    which, rule = tag.split("_")
    use_north = (lat >= 37.75) if which == "same" else (lat < 37.75)
    return use_north, "north_" + rule, "south_" + rule


def means(tag, lat):
    """One array per fit in the common order. No site enters as a predictor."""
    if tag in FIXED:
        f = FILE if tag in MODELS else ALTERNATIVES
        with np.load(f) as packet:
            a = packet[tag]
            yield 0, np.broadcast_to(a[..., None], a.shape + (7,))
    elif tag in COMBINED:
        north, high, low = composite(tag, lat)
        for (i, a), (j, b) in zip(means(high, lat), means(low, lat)):
            assert i == j
            yield i, np.where(north[None, :, None], a, b)
    elif tag in MAIN:
        for seed in SEEDS:
            file = PRED / f"{tag}_{seed}.npz"
            info = read(file.with_suffix(".json"))
            assert (
                info["data"] == digest(file)
                and info["seed"] == seed
                and info["model"] == tag
            )
            with np.load(file) as pkt:
                p = pkt["p"]
                assert list(p.shape) == info["shape"] and np.isfinite(p).all()
            yield seed, p
    else:
        raise KeyError(tag)
