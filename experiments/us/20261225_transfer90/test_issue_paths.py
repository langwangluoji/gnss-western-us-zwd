"""Unit-level identity of prefixes, spatial masks, and reconstruction of frozen arrays."""

import numpy as np
import pytest
import torch
import casework
from casework import Frame, frames, network, prepare
from second_paths import (
    TAGS,
    CARRY,
    attention,
    feature_graph,
    HEADS,
    SEEDS,
    names,
    traces,
    absolute,
    NEARS,
    LONGS,
)
from responses import SHORT, GRUS
from refit import schedule
from fit_responses import model_from
from compare import windows


def fake(near="western", long="pooled", name="adaptive"):
    return dict(
        near=[near, name],
        long=[long, "gru_today"],
        cycle="mu",
        beta={k: np.zeros((4, 3)) for k in CARRY},
        selected="early",
    )


def test_schedule_coverage():
    assert len(frames()) == 45
    assert len({v.path.name for v in frames()}) == 45
    with pytest.raises(AssertionError):
        Frame("west", "sonde", 2017)
    for near in ["western", "pooled"]:
        for long in ["western", "pooled"]:
            for short in ["aggregate", "location"]:
                d = fake(near, long, short)
                assert set(names(d)) == set(TAGS)
                runs = schedule(d)
                assert sum(map(len, runs.values())) * len(SEEDS) == 36
                assert all(k in runs[near] for k in SHORT)
                assert all(k in runs[long] for k in GRUS)


def test_actual_frame_prefix_archives(tmp_path, monkeypatch):
    # Previous core archives can be read without any target evaluation records.
    c = Frame("west", "target", 2018)
    ids = np.array([0, 4, 12, 14])
    i = 151
    net = network(c, i, ids)
    f = prepare(net)
    assert net[0].shape[0] == c.orig[i] + 1
    assert net[5] == c.orig[0] and not set(net[2].station) & set(net[3].station)
    assert not {"y", "labels", "truth"} & set(f)
    if (c.path / "core.json").exists():
        np.testing.assert_allclose(
            c.read("season")[i, ids], windows(f["season"])[0], atol=0.0002
        )
        assert c.read("persistence").shape == (275, 96, 90)
    torch.set_num_threads(2)
    x, g = feature_graph(net, f, "cpu")
    for tag in HEADS:
        model = model_from(tag, 2012).eval()
        y = attention(model, x, g)
        assert y.shape == (1, 4, 4, 6)
        assert np.nanmin(y[..., 4]) >= 0.99999 and np.nanmax(y[..., 4]) <= 24.00001
        assert (abs(y[..., 1:3]) <= y[..., 0:1] + 1.0e-4).all()
        if tag == "fixed":
            fixed = y
        else:
            # Zero-initialized log-weight change is exactly the fixed prior.
            np.testing.assert_array_equal(y, fixed)
    monkeypatch.setattr(casework, "PATH", tmp_path)
    save = casework.Save(c, "toy", {"tag": "x"})
    daily = np.arange(365 * 96, dtype="f4").reshape(365, 96)
    save.write("anchor.npy", daily)
    save.write("persistence.npy", daily[:-90])
    save.commit(x=1)
    assert casework.complete(c, "toy", {"tag": "x"})
    np.testing.assert_equal(c.read("anchor"), windows(daily))
    np.testing.assert_equal(c.read("persistence")[..., 30], daily[:-90])
    with pytest.raises(AssertionError):
        casework.complete(c, "toy", {"tag": "y"})
    with open(c.path / "anchor.npy", "ab") as h:
        h.write(b"test")
    with pytest.raises(ValueError):
        casework.complete(c, "toy", {"tag": "x"})


def test_unfitted_paths_structural_identity():
    c = Frame("west", "target", 2017)
    net = network(c, 136, [0, 1, 2, 3, 4])
    f = prepare(net)
    for label in ("aggregate", "adaptive"):
        d = fake(name=label)
        models = {
            k: [model_from(kind, 2012).eval() for _ in SEEDS]
            for k, (p, kind) in names(d).items()
        }
        detail = {}
        a = dict(traces(net, f, models, d, "cpu", detail))
        expected = 1 + len(CARRY) + 4 * len(TAGS)
        assert len(a) == expected
        for key in NEARS:
            assert a[key].shape == (1, 5, 7)
            for seed in SEEDS:
                np.testing.assert_array_equal(a[key], a[f"{key}_s{seed}"])
        for key in LONGS:
            assert a[key].shape == (1, 5, 90)
        np.testing.assert_array_equal(a["project_early"][..., :7], a["near_" + label])
        np.testing.assert_array_equal(a["project_three"][..., 7:], a["anchor"][..., 7:])
        np.testing.assert_array_equal(
            a["project_raw_late"][..., 30:], a["long_gru_today"][..., 30:]
        )
        assert np.isfinite(detail["projection"]).all()
        assert detail["projection"].shape == (1, 5, 4, 3)
        np.testing.assert_equal(absolute(f, np.zeros((1, 5, 90))), a["anchor"])
