"""Annual reference fits, fixed daily paths and hard-cutoff replay on the Pacific frames."""

import argparse
from dataclasses import dataclass
import json
import numpy as np
import pandas as pd
from pacific_frame import (
    HERE,
    RAW,
    REGIONS,
    PERIOD,
    N,
    SEED,
    sha,
    origins,
    timeidx,
    durable,
)
from pacific_inputs import network, stations, remote
from pacific_signal import samples, block
from pacific_response import fit, predict, extend, RULES
from make_issues import Engine, code as common, near
from annual_surface import build
from reference_update import combine
from casework import prepare, Save, complete
from compare import windows
from forecast import metadata

HOME = RAW / "issued"
GROUP = "trajectory"
STATIC = ("season", "twelve", "calendar")
ORIGINAL = ("persistence", "split", "gru")
METHODS = (*STATIC, *ORIGINAL, "early", *RULES)


def version():
    f = common()
    for name in (
        "protocol.json",
        "response_plan.json",
        "pacific_frame.py",
        "pacific_inputs.py",
        "pacific_signal.py",
        "pacific_response.py",
        "pacific_issue.py",
        "sites.csv",
        "geography.json",
        "static.csv",
        "terrain.json",
        "reference_inputs.json",
        "reference_sources.csv",
    ):
        f["pacific_" + name] = sha(HERE / name)
    return f


@dataclass(frozen=True)
class Case:
    region: str
    year: int
    full = True
    soundings = False
    name = "target"

    def __post_init__(self):
        assert self.region in REGIONS and self.year in PERIOD

    @property
    def key(self):
        return self.region

    @property
    def orig(self):
        return origins(self.year)

    @property
    def path(self):
        return HOME / f"{self.region}_{self.year}"

    def query(self):
        return stations(self.region, "target")

    def manifest(self):
        return json.loads((self.path / f"{GROUP}.json").read_bytes())

    def package(self, key):
        p = self.path / (key + ".npz")
        assert sha(p) == self.manifest()["arrays"][p.name]["sha256"]
        with np.load(p, allow_pickle=False) as d:
            return dict(d)

    def info(self):
        d = self.package("info")
        assert np.array_equal(d["names"], self.query().station.values)
        assert np.array_equal(d["origins"], self.orig)
        return d

    def read(self, name):
        assert name in METHODS
        a = np.load(self.path / (name + ".npy"), mmap_mode="r")
        if name in STATIC:
            return windows(a)
        if name == "persistence":
            return np.broadcast_to(a[..., None], (*a.shape, 90))
        assert a.shape == (len(self.orig), N, 90)
        return a


def cases(regions=REGIONS, years=PERIOD):
    return [Case(r, y) for r in regions for y in years]


def parameters(net, m, stations, year):
    z, _, r, q, _, cut = net
    assert cut == timeidx(f"{year}-01-01")
    hist = samples(z[:cut], r, q, m[:cut], stations, 2005, year)
    p, stats = fit(hist, len(q))
    summary = {
        str(k): dict(
            starts=len(v.orig),
            complete=int(np.isfinite(v.outcome).all((1, 2)).sum()),
            region_refs=v.ref_count,
            remote_refs=v.remote_count,
            last_label=int(v.orig[-1]) + 90,
        )
        for k, v in hist
    }
    assert all(d["last_label"] < cut for d in summary.values())
    assert not stats["estimated"] or stats["label_end"] < cut
    return p, dict(**stats, history=summary)


def paths(engine, net, f, m, station, year, coef, ids=None):
    z, h, r, q, o, cut = net
    assert len(z) == len(m) == o[-1] + 1 and len(o) > 0
    s = build(z[:cut], r, q, o, cut, f)
    for name in STATIC[:2]:
        yield name, s.choices[name]
    climate = combine(s, engine.fit["calendar"])
    yield "calendar", climate
    yield from engine.old.results(f, z, h, r, q, ORIGINAL, 2017)
    first = windows(climate).copy()
    first[..., :7] = near(net, f, engine.local, engine.device)
    yield "early", first
    current = block(z, r, q, m, station, year, o, False)
    v = predict(current, coef, ids)
    for name in RULES:
        yield name, extend(name, first, windows(s.scale), v)


def issue(c, engine, ver):
    if complete(c, GROUP, ver):
        print("verified", c.path.name, flush=True)
        return
    net = network(c.region, c.year)
    g, m = remote(int(c.orig[-1]) + 1)
    p, info = parameters(net, m, g, c.year)
    f = prepare(net)
    s = Save(c, GROUP, ver)
    s.write("info.npz", metadata(f, net[2], net[3]))
    s.write("response.npz", p)
    written = []
    for name, v in paths(engine, net, f, m, g, c.year, p):
        if name == "persistence":
            assert np.ptp(v, axis=-1).max() == 0.0
            v = v[..., 0]
        s.write(name + ".npy", v)
        written.append(name)
    assert sorted(written) == sorted(METHODS)
    s.commit(
        methods=written,
        fit=info,
        cut=int(c.orig[0]),
        last_record=int(c.orig[-1]),
        last_valid=int(c.orig[-1]) + 90,
    )
    print(c.path.name, info["starts"], info["years"], info["estimated"], flush=True)


def replay(c, engine, ver):
    assert complete(c, GROUP, ver)
    ids = np.sort(
        np.random.default_rng(SEED + c.year + REGIONS.index(c.region)).choice(
            N, 8, replace=False
        )
    )
    params = c.package("response")
    rows = []
    for ix in (0, 59, len(c.orig) // 2, len(c.orig) - 91, len(c.orig) - 1):
        g, m = remote(int(c.orig[ix]) + 1)
        net = network(c.region, c.year, ix, ids)
        f = prepare(net)
        for name, v in paths(engine, net, f, m, g, c.year, params, ids):
            b = windows(v) if v.ndim == 2 else v
            err = np.abs(b[0] - c.read(name)[ix, ids])
            assert err.max() < 0.005, (c, name, err.max())
            rows.append(
                dict(
                    region=c.region,
                    year=c.year,
                    issue=ix,
                    model=name,
                    values=err.size,
                    max_mm=err.max(),
                    mean_mm=err.mean(),
                )
            )
    assert len(rows) == 5 * len(METHODS)
    print(c.path.name, "difference", max(r["max_mm"] for r in rows), flush=True)
    return rows


def collect(ver, write=True):
    rows = []
    support = []
    for c in cases():
        assert complete(c, GROUP, ver)
        d = c.manifest()
        inf = c.info()
        assert sorted(d["methods"]) == sorted(METHODS) and d["cut"] == inf["cut"]
        assert (
            d["last_record"] == int(c.orig[-1])
            and d["last_valid"] == d["last_record"] + 90
        )
        assert d["fit"].get("label_end", -1) < d["cut"]
        assert set(inf["names"]).isdisjoint(inf["refs"])
        for name, b in d["arrays"].items():
            rows.append(
                dict(
                    region=c.region,
                    year=c.year,
                    file=name,
                    sha256=b["sha256"],
                    bytes=b["bytes"],
                    manifest=sha(c.path / f"{GROUP}.json"),
                )
            )
        for y, b in d["fit"]["history"].items():
            support.append(dict(region=c.region, year=c.year, training_year=y, **b))
        early = c.read("early")
        np.testing.assert_array_equal(early[..., 7:], c.read("calendar")[..., 7:])
        for k in RULES:
            np.testing.assert_array_equal(early[..., :7], c.read(k)[..., :7])
    assert len(rows) == len(cases()) * (len(METHODS) + 2)
    for name, u in [("issued", rows), ("support", support)]:
        p = HERE / (name + ".csv")
        assert write or p.is_file()
        durable(p, pd.DataFrame(u).to_csv(index=False, lineterminator="\n").encode())
    return len(rows), sum(r["bytes"] for r in rows)


if __name__ == "__main__":
    import torch

    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("issue", "audit", "collect"))
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    p.add_argument("--regions", nargs="+", choices=REGIONS, default=REGIONS)
    p.add_argument("--years", nargs="+", type=int, choices=PERIOD, default=PERIOD)
    a = p.parse_args()
    torch.set_num_threads(3)
    v = version()
    if a.step == "collect":
        print(collect(v))
    else:
        engine = Engine(a.device)
        audit = []
        for c in cases(a.regions, a.years):
            if a.step == "issue":
                issue(c, engine, v)
            else:
                audit.extend(replay(c, engine, v))
        assert v == version()
        if tuple(a.regions) == REGIONS and tuple(a.years) == PERIOD:
            if a.step == "issue":
                print(collect(v))
            else:
                durable(
                    HERE / "prefix.csv",
                    pd.DataFrame(audit)
                    .to_csv(index=False, lineterminator="\n", float_format="%.10g")
                    .encode(),
                )
