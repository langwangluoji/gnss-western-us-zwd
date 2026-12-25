"""Crossed initialization and fixed training draw schedules. No model imports."""

from itertools import product
from domain import HERE, STORE
from catalog import SEEDS, fit_directory
from resampling import FACTORIAL

INITIAL = (17, 42, 73)
ORDER = SEEDS
CELLS = tuple(product(INITIAL, ORDER))
ARCH = (*FACTORIAL, "attention")
LOSS = {
    "no_increment": (0, 1, 1),
    "no_composite": (1, 0, 1),
    "no_both": (0, 0, 1),
    "no_auxiliary": (1, 1, 0),
    "point_only": (0, 0, 0),
}
LOSS_MODELS = ("111", "marginal", *LOSS)
BANK = STORE / "replication"
FOLDER = BANK / "fits"
PACKETS = BANK / "issued"
INDEX = HERE / "replicate_issued.csv"
LOCK = FOLDER / "lock.json"
PLAN = HERE / "replicate_plan.json"


def experiments(slot=None):
    """Train by schedule, without training either original diagonal again."""
    for i, sampler in enumerate(ORDER):
        if slot is not None and slot != i:
            continue
        for ini in INITIAL:
            if ini != sampler:
                for tag in ARCH:
                    yield tag, ini, sampler
        for tag in LOSS:
            yield tag, sampler, sampler


def uses_archive(tag, init, schedule):
    return init == schedule and tag in (*ARCH, "marginal")


def group(tag, init, schedule):
    if uses_archive(tag, init, schedule):
        return fit_directory(tag, schedule)
    if (tag, init, schedule) not in set(experiments()):
        raise ValueError("Unregistered fit")
    return FOLDER / f"init_{init}" / f"{tag}_{schedule}"


def ident(tag, init, schedule):
    return f"{tag}_i{init}_s{schedule}"


def issued(tag, init, schedule):
    if uses_archive(tag, init, schedule):
        return STORE / "predicted" / f"{tag}_{schedule}.npz"
    return PACKETS / (ident(tag, init, schedule) + ".npz")
