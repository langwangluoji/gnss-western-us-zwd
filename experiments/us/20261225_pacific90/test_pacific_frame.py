import numpy as np
import pandas as pd
from pacific_frame import (
    generate,
    sites,
    REGIONS,
    NEW,
    N,
    PERIOD,
    STOP,
    jobs,
    origins,
    geo_km,
    PACIFIC,
    frame,
    timeidx,
    past,
    cKDTree,
    HERE,
    sha,
    META_FILE,
    json,
)
from pacific_fetch import ready


def test_frame():
    generate()
    df = sites()
    assert df.station.is_unique
    assert len(df) == 303
    assert len(sites(role="target")) == 160
    assert set(sites("remote").box) == set(PACIFIC)
    assert not set(df.station) & set(past().station)
    assert cKDTree(geo_km(past())).query(geo_km(df))[0].min() >= 5
    for reg in REGIONS:
        r = sites(reg, "reference") if reg in NEW else frame(reg, "reference")
        f = sites(reg, "target")
        assert len(f) == N
        assert not set(r.station) & set(f.station)
        assert cKDTree(geo_km(r)).query(geo_km(f))[0].min() >= 5
    assert sha(HERE / "sites.csv") == json.loads(META_FILE.read_bytes())["sites"]


def test_dates():
    u = np.concatenate([origins(y) for y in PERIOD])
    assert len(u) == 3287 and np.all(np.diff(u) == 1)
    assert u[-1] + 90 == timeidx(STOP) - 1
    k = list(jobs("reference"))
    l = list(jobs("target"))
    assert len(set(k)) == len(k) == 2752 and len(set(l)) == len(l) == 1600
    assert max(y for _, _, y in k) == 2025 and min(y for _, _, y in l) == 2017
    assert not {s for _, s, _ in k} & {s for _, s, _ in l}


def test_geometry():
    t = pd.read_csv(HERE / "static.csv", dtype={"station": str})
    assert (
        sha(HERE / "static.csv")
        == json.loads((HERE / "terrain.json").read_bytes())["output"]
    )
    assert t.station.tolist() == sites().query("region!='remote'").station.tolist()
    assert t.coast_km.between(0, 1000).all()
    assert (
        np.isfinite(
            t[["slope_e", "slope_n", "x", "y", "height", "dheight", "rough500"]]
        )
        .all()
        .all()
    )


def test_inventory(tmp_path):
    f = tmp_path / "f.zip"
    assert not ready(None, f)
    assert ready(dict(status="404"), f)
    f.write_bytes(b"123")
    assert not ready(dict(status="404"), f)
    assert ready(dict(status="200", bytes=3, sha256=sha(f)), f)
    assert not ready(dict(status="200", bytes=2, sha256=sha(f)), f)
    assert not ready(dict(status="200", bytes=3, sha256=""), f)
