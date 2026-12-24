"""Named numerical outputs and read-only inputs for the third evaluation."""

from dataclasses import dataclass
import json

import numpy as np

from archive_design import DOMAINS, RAW, sha
from calendar_inputs import ALL, hours_end, geometry, references
from compare import windows
from annual_surface import CALENDARS
from reference_update import BLOCKS

ROOT = RAW / "issued"
OLD = ("split", "gru", "persistence", "damped", "ridge", "anomaly")
PROJECT = "project_early"
ACTUAL = (
    "early",
    "dynamic",
    "fixed",
    "regional",
    "local",
    "no_early",
    "previous",
    "history",
)
METHODS = (*CALENDARS, "calendar", *ACTUAL, PROJECT, *OLD)
GROUP = "points"
assert set(BLOCKS[1:]) <= set(ACTUAL) and len(set(METHODS)) == len(METHODS)


def read_json(p):
    return json.loads(p.read_bytes())


@dataclass(frozen=True)
class Trial:
    region: str
    year: int
    name = "target"
    soundings = False

    def __post_init__(self):
        assert self.region in DOMAINS and self.year in ALL

    @property
    def key(self):
        return self.region

    @property
    def path(self):
        return ROOT / f"{self.region}_{self.year}"

    def query(self):
        return geometry(self.region, self.name)

    @property
    def orig(self):
        return hours_end(self.year)

    def manifest(self):
        return read_json(self.path / (GROUP + ".json"))

    def info(self):
        path = self.path / "info.npz"
        assert self.manifest()["arrays"][path.name]["sha256"] == sha(path)
        with np.load(path) as archive:
            d = dict(archive)
        assert np.array_equal(d["names"], self.query().station.values)
        assert np.array_equal(d["origins"], self.orig)
        return d

    def read(self, name):
        assert name in METHODS
        a = np.load(self.path / (name + ".npy"), mmap_mode="r")
        if name in (*CALENDARS, "calendar"):
            a = windows(a)
        if name == "persistence":
            a = np.broadcast_to(a[..., None], (*a.shape, 90))
        assert len(a) == len(self.orig) and a.shape[-1] == 90
        return a


def trials(regions=DOMAINS, years=ALL):
    return [Trial(reg, y) for reg in regions for y in years]


def network(trial, index=None, ids=None):
    o = trial.orig
    cut = int(o[0])
    if index is not None:
        assert 0 <= index < len(o)
        o = o[index : index + 1]
    r, z, h = references(trial.region, int(o[-1]) + 1)
    q = trial.query()
    if ids is not None:
        q = q.iloc[ids].reset_index(drop=True)
    assert set(q.station).isdisjoint(r.station)
    return z, h, r, q, o, cut
