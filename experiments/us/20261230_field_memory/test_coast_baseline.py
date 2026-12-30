"""Only synthetic arrays and published summaries. Never open a station series."""
import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture()
def base(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent))
    return importlib.import_module("coast_baseline")


def test_label_permissions(base):
    cfg = base.locked()
    ref, query, reserved = [cfg[k][0] for k in ("reference", "development", "reserved")]
    for site, year, scoring in [(query,2016,False),(query,2018,False),(query,2017,True),
                                (reserved,2018,False),(reserved,2018,True),(ref,2018,True),
                                (query,2019,True),(ref,2019,False)]:
        with pytest.raises(PermissionError):
            base.read_label(site,year,cfg,scoring=scoring)


def test_registered_partition(base):
    cfg = base.locked()
    coords = {r["site"]: (float(r["lon"]),float(r["lat"])) for r in base.read_csv(base.HERE/"catalogue.csv")
              if int(r["connected"])}
    base.check_split(cfg, coords)
    coords[cfg["development"][0]] = coords[cfg["reference"][1]]
    with pytest.raises(ValueError, match="Spatial cell"):
        base.check_split(cfg, coords)


def test_tide_training_and_extrapolation(base):
    t = np.arange(130)
    y = 2+3*np.sin(np.pi*t/6)-.5*np.cos(np.pi*t/12)
    train = y[:100,None].copy()
    train[::7] = np.nan
    predicted = base.harmonics(100,30,train,[30,15])
    np.testing.assert_allclose(predicted[:,0], y[100:],atol=1e-10)
    with pytest.raises(ValueError):
        base.harmonics(100,30,y[:,None],[30,15])


def test_idw_does_not_read_future(base):
    d = np.array([[1000.,2000.]])
    x = np.array([[0., 5.], [2.,np.nan], [np.nan,np.nan],[3.,1.]])
    np.testing.assert_allclose(base.idw(x,d)[:,0], [1.,2.,np.nan,2.6],equal_nan=True)
    clock = np.arange(8.).reshape(4,2)
    before = base.predict(x,clock,np.array([0]),3,d,d)
    x[1:] = 9999
    after = base.predict(x,clock,np.array([0]),3,d,d)
    for name in before:
        np.testing.assert_array_equal(before[name],after[name])
    assert before["water_plus_tide_change"].item() == pytest.approx(7.)


def test_micro_seas(base):
    import shapely
    area = shapely.box(0,0,10000,7000)-shapely.box(4500,0,5500,5600)
    distances, dq, dr = base.water_paths(area,[[2000,1000]],[[8000,1000]],250)
    assert distances[0,0]>11000 and max(dq[0],dr[0]) < 250


def test_station_macro_reproduces(base):
    cfg = base.locked()
    rows = base.read_csv(base.HERE/"dev_station.csv")
    overall = base.read_csv(base.HERE/"dev_macro.csv")
    assert len(rows) == 84 and len(overall) == 28
    for r in overall:
        subset = [s for s in rows if (r["model"],r["lead"]) == (s["model"],s["lead"])]
        assert {s["site"] for s in subset} == set(cfg["development"])
        assert sum(int(s["n"]) for s in subset) == int(r["n"])
        assert all(sum(int(s[f"q{i}"]) for i in range(1,5)) == int(s["n"]) for s in subset)
        vals = [float(s["rmse_m"]) for s in subset]
        assert abs(sum(vals)/3 - float(r["macro_m"])) < 1e-9
        assert abs((sum(vals)-max(vals))/2 - float(r["omit_min_m"])) < 1.1e-9
        assert abs((sum(vals)-min(vals))/2 - float(r["omit_max_m"])) < 1.1e-9
    paths = base.read_csv(base.HERE/"dev_paths.csv")
    assert len(paths) == 21
    assert all(float(r["path250_m"])>=float(r["chord_m"]) for r in paths)
