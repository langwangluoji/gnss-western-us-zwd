"""Synthetic zipped days, time alignment and closed release gate."""

import gzip
import zipfile
import numpy as np
import pytest

from domain import digest, utc, schedule
import release


def body(day, extra=0.0):
    lines = [
        "+TROP/STA_COORDINATES",
        f" TEST A B C 12 4 {9+extra}",
        "-TROP/STA_COORDINATES",
        "+TROP/SOLUTION",
        "*SITE EPOCH TROTOT SIG TRWET",
    ]
    # Hour 0 has exactly six admissible samples. Hour 1 is missing.
    # Hour 2 has two conflicting entries for one epoch.
    for hour, nt in [(0, 8), (1, 5), (2, 12)]:
        for i in range(nt):
            v = (
                -1
                if hour == 0 and i == 6
                else 701 if hour == 0 and i == 7 else 90 + 2 * i
            )
            lines.append(f" TEST 26:{day:03}:{hour*3600+300*i:05} 2300.0 0.2 {v}")
    lines.extend([f" TEST 26:{day:03}:07200 2300.0 0.2 650", "-TROP/SOLUTION"])
    return gzip.compress(("\n".join(lines) + "\n").encode())


def test_calendar_and_masks(tmp_path):
    p = tmp_path / "synthetic.trop.zip"
    with zipfile.ZipFile(p, "w") as f:
        f.writestr("TEST.2026.001.trop.gz", body(1))
        f.writestr("TEST.2026.002.trop.gz", body(2, 130))
        f.writestr("TEST.2026.003.trop.gz", body(3))
        f.writestr("TEST.2026.004.trop.gz", b"unused")
    pos = np.array([12.0, 4.0, 9.0])
    first = utc("2026-01-01")
    v, meta = release.archive(p, digest(p), "TEST", 2026, pos, first + 48)
    assert len(v) == 49 and np.isfinite(v).sum() == 3
    assert v[0] == 95.0 and v[2] == 102.0 and np.isnan(v[1]) and v[-1] == 95.0
    assert meta["duplicate_epochs"] == 2 and meta["bad_coord"] == 1
    assert meta["valid_hours_before_cut"] == 3 and meta["bad_format"] == 0
    assert meta["negative"] == meta["high"] == 2
    from audit_record import reread

    _, _, alt = reread(("TEST", 2026, pos, p, digest(p), 49))
    np.testing.assert_array_equal(alt, v)
    missing, record = release.archive(None, "", "TEST", 2026, pos, first + 48)
    assert not np.isfinite(missing).any() and record["archive"] == 0
    with pytest.raises(ValueError):
        release.archive(p, "wrong", "TEST", 2026, pos, first + 1)


def test_endpoint():
    times = schedule()
    start = utc("2025-01-01")
    labels = np.arange(int(times[-1]) - start + 7, dtype=float)[:, None] % 650
    y = release.select(labels, times, start)
    assert y.shape == (2676, 1, 7)
    assert (y[-1, 0] == labels[-7:, 0]).all()
    assert y[0, 0, 0] == 0 and times[-1] + 6 == utc("2026-11-01T02")
    with pytest.raises(ValueError):
        release.select(labels[:-1], times, start)


def test_locked(tmp_path, monkeypatch):
    monkeypatch.setattr(release, "OPENED", tmp_path / "absent.json")
    monkeypatch.setattr(release, "SEAL", tmp_path / "absent_final.json")
    monkeypatch.setattr(release, "ARCHIVES", tmp_path)
    with pytest.raises(PermissionError):
        release.archive(
            tmp_path / "dummy", "", "TEST", 2026, np.zeros(3), utc("2026-01-01")
        )
    with pytest.raises(PermissionError):
        release.released()
