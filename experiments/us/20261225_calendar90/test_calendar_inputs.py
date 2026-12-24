import json
import numpy as np
import pandas as pd
import pytest

import archive_design as design
import calendar_inputs as sources
import public_data as download


def test_spatial_set_and_previous_splits():
    data = design.sites()
    summary = design.inspect_grid(data)
    prior = json.loads(design.META_RECORD.read_bytes())["summary"]
    for k in ["previous_min_km", "minimum_km"]:
        assert summary[k] == pytest.approx(prior[k], abs=1.0e-5)
    assert len(data) == 4 * (80 + 56)
    for key in design.DOMAINS:
        assert len(sources.geometry(key, "reference")) == 80
        new = sources.geometry(key, "target")
        assert new.station.is_unique and len(new) == 56
        assert (new.rough >= 0).all() and (new.coast_km >= 0).all()


def test_registry_frames():
    a, b, c = [set(design.jobs(k)) for k in download.PHASES]
    assert (len(a), len(b), len(c)) == (3090, 3200, 2240)
    assert a.isdisjoint(b)
    assert {s for _, s, _ in a | b}.isdisjoint({s for _, s, _ in c})
    assert max(k[-1] for k in a) == 2016 and min(k[-1] for k in b) == 2017
    assert all(k[0].endswith("_target") for k in c)


def test_boundaries():
    for y in sources.ALL:
        dates = sources.hours_end(y)
        assert dates[-1] + 90 == sources.annual_stop(y) - 1
        assert (np.diff(dates) == 1).all()
        assert len(dates) == (
            244 if y == 2026 else 275 + int(pd.Timestamp(y, 1, 1).is_leap_year)
        )
        assert ("02-29" in sources.monthday(y)) == (y in (2020, 2024))


def test_label_lock(monkeypatch):
    def blocked(k):
        if k == "targets":
            raise PermissionError

    monkeypatch.setattr(sources, "need_release", blocked)
    for fun, args in [
        (sources.labels, ("france", 2019)),
        (sources.ingest, ("targets", 2)),
        (sources.make, ("france", "targets", 2)),
    ]:
        with pytest.raises(PermissionError):
            fun(*args)


def test_series_is_prefix_only(monkeypatch):
    calls = []

    def fake(r, phase):
        calls.append(phase)
        ref = sources.geometry(r, "reference")
        a = sources.CUT - 20 if phase == "before" else sources.CUT
        return dict(
            z=np.ones((20, len(ref))),
            start=a,
            names=ref.station.values,
            recent=np.ones((20, len(ref), 4)),
        )

    monkeypatch.setattr(sources, "stored", fake)
    _, z, h = sources.references("plains", sources.CUT)
    assert len(z) == sources.CUT and calls == ["before"]
    assert np.isnan(z[:-20]).all() and np.isfinite(h[-20:]).all()
    _, z, h = sources.references("plains", sources.CUT + 5)
    assert (
        calls == ["before", "before", "issues"] and len(z) == len(h) == sources.CUT + 5
    )
    assert np.isfinite(z).sum() == 25 * 80
    with pytest.raises(AssertionError):
        sources.references("france", sources.timeidx("2026-12-02"))
