"""Shared read-only frame for forecast generation and mutually paired verification."""

from dataclasses import dataclass
import json
import os
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from transfer_setup import ROOT, HERE, YEARS, REGIONS, dump, sha
from observations import frame, references
from daily import T0, timeidx
from season import xy
from state import calendar, state
from separation import climatology

PATH = ROOT / "issued"
ROLES = ("target", "sonde")


@dataclass(frozen=True)
class Frame:
    region: str
    name: str
    year: int

    def __post_init__(self):
        assert self.name in ROLES and self.region in REGIONS and self.year in YEARS
        assert self.name != "sonde" or self.region != "west"

    @property
    def key(self):
        return f"{self.region}_{self.name}"

    @property
    def soundings(self):
        return self.name == "sonde"

    @property
    def path(self):
        return PATH / (self.key + "_" + str(self.year))

    def query(self):
        return frame(self.region, self.name)

    @property
    def orig(self):
        return calendar(self.year)

    def info(self):
        p = self.path / "info.npz"
        assert sha(p) == record(self, "core")["arrays"][p.name]["sha256"]
        with np.load(p) as f:
            d = dict(f)
        assert np.array_equal(d["names"], self.query().station.values)
        assert np.array_equal(d["origins"], self.orig)
        return d

    def matrix(self, name):
        return np.load(self.path / (name + ".npy"), mmap_mode="r")

    def read(self, name):
        y = self.matrix(name)
        if y.ndim == 2:
            from compare import windows

            if name == "persistence":
                return np.broadcast_to(y[..., None], (*y.shape, 90))
            y = windows(y)
        assert y.shape[0] == len(self.orig) and y.shape[-1] in [7, 90]
        return y


def frames(regions=REGIONS, roles=ROLES, years=YEARS):
    return [
        Frame(r, k, y)
        for r in regions
        for k in roles
        if r != "west" or k != "sonde"
        for y in years
    ]


def subset(net, cols=None, rows=None):
    z, h, r, q, o, cut = net
    if cols is not None:
        z, h = z[:, cols], h[:, cols]
        r = r[cols].reset_index(drop=True)
    if rows is not None:
        q = q.iloc[rows].reset_index(drop=True)
    assert set(q.station).isdisjoint(r.station)
    return z, h, r, q, o, cut


def network(case, ix=None, ids=None):
    """ix is an optional single issue index. Return only the prefix through that issue."""
    o = case.orig
    cut = int(o[0])
    assert cut == timeidx(f"{case.year}-01-01")
    if ix is not None:
        assert 0 <= ix < len(o)
        o = o[ix : ix + 1]
    last = T0 + pd.Timedelta(days=int(o[-1]) + 1)
    r, z, h = references(case.region, last)
    assert len(z) == len(h) == o[-1] + 1
    q = case.query()
    use = cdist(xy(q), xy(r)).min(0) >= (2.0 if case.soundings else 0.0)
    if case.soundings:
        dist = cdist(xy(q), xy(r[use])).min(1)
        assert np.all(dist >= 2.0)
        np.testing.assert_allclose(dist, q.retained_km, atol=1.0e-5)
    return subset((z, h, r, q, o, cut), use, ids)


def prepare(net):
    z, h, r, q, o, cut = net
    assert cut <= o[0] and o[-1] + 1 == len(z) and h.shape[:2] == z.shape
    f = state(z, h, r, q, o, cut)
    f.update(climatology(f, z[:cut], r, q))
    assert "labels" not in f and "y" not in f
    assert len(f["season"]) == len(o) + 90 and np.array_equal(f["stations"], q.station)
    return f


def record(c, phase):
    return json.loads((c.path / (phase + ".json")).read_bytes())


def complete(c, phase, versions):
    path = c.path / (phase + ".json")
    if not path.is_file():
        return False
    m = record(c, phase)
    assert m["code"] == versions, (c, phase, "source changed")
    assert m["case"] == c.path.name
    for label, row in m["arrays"].items():
        if sha(c.path / label) != row["sha256"]:
            raise ValueError(f"File changed: {c.path.name}/{label}")
    return True


class Save:
    def __init__(self, case, phase, versions):
        self.case = case
        self.phase = phase
        self.versions = versions
        self.folder = case.path
        self.folder.mkdir(exist_ok=True, parents=True)
        self.entries = {}
        self.shape = (len(case.orig), len(case.query()))
        assert not (self.folder / (phase + ".json")).exists()

    def write(self, label, values):
        path = self.folder / label
        assert label not in self.entries
        tmp = path.with_suffix(path.suffix + ".tmp")
        if label.endswith(".npy"):
            u = np.asarray(values, dtype="f4", order="C")
            assert np.isfinite(u).all() and np.all(u >= 0), label
            assert u.shape in [
                self.shape,
                (self.shape[0] + 90, self.shape[1]),
                (*self.shape, 7),
                (*self.shape, 90),
            ], (label, u.shape)
            info = dict(shape=list(u.shape), low=float(u.min()), high=float(u.max()))
            with tmp.open("wb") as f:
                np.save(f, u, allow_pickle=False)
        else:
            assert label.endswith(".npz") and isinstance(values, dict)
            info = dict(fields=sorted(values))
            assert all(np.asarray(k).dtype != object for k in values.values())
            with tmp.open("wb") as f:
                np.savez(f, **values)
        if path.exists() and sha(path) != sha(tmp):
            raise RuntimeError(
                f"Unfinished files differ: {path}. Inspect before continuing."
            )
        os.replace(tmp, path)
        self.entries[label] = dict(sha256=sha(path), bytes=path.stat().st_size, **info)

    def commit(self, **details):
        assert self.entries
        dump(
            dict(
                case=self.folder.name,
                phase=self.phase,
                code=self.versions,
                arrays=self.entries,
                **details,
            ),
            self.folder / (self.phase + ".json"),
        )
        assert complete(self.case, self.phase, self.versions)


def report(phase, versions):
    rows = []
    for c in frames():
        assert complete(c, phase, versions)
        m = record(c, phase)
        p = c.path / (phase + ".json")
        digest = sha(p)
        for label, row in m["arrays"].items():
            rows.append(
                dict(
                    panel=c.key,
                    year=c.year,
                    file=label,
                    bytes=row["bytes"],
                    sha256=row["sha256"],
                    manifest=digest,
                )
            )
    s = pd.DataFrame(rows)
    assert not s.duplicated(["panel", "year", "file"]).any()
    s.to_csv(HERE / (phase + "_forecast.csv"), index=False)
    print(phase, len(s), "files", int(s.bytes.sum()), "bytes", flush=True)
