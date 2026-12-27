"""Synthetic CPU tests. No fitted weights or reference arrays needed."""

import holes as h
import numpy as np
import torch
import pytest
from unittest.mock import Mock
from contextlib import nullcontext

torch.set_num_threads(1)


class Fake(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.offset = torch.nn.Parameter(torch.tensor(0.0))
        self.calls = []

    def forward(self, x, g, q, active, issue):
        assert not self.training and not torch.is_grad_enabled()
        assert x.shape == (*active.shape, 337) and x.shape[1] == g.shape[1]
        assert x[~active].isnan().all()
        assert x.isfinite().any(dim=(1, 2)).all()
        self.calls.append((q.shape[1], active[0].tolist(), issue.tolist()))
        z = x.nan_to_num().sum((1, 2)) + self.offset
        out = (z[:, None] + 1000 * q[..., 0] - 80) / 45
        return out[..., None].expand(-1, -1, 7), None, None


def fixture():
    q = np.zeros((3, 8))
    q[:, 0] = [0, 0.15, 0.35]
    g = np.zeros((4, 8))
    g[:, 0] = [0, 0.4, 0.19, 0.75]
    groups = np.array([1, 1, 2, 3])
    x = np.full((3, 4, 337), np.nan)
    x[0, :, -1] = [1, 2, 4, 8]
    x[1, 0, -1] = 16
    x[2, 3, 0] = 32
    return np.arange(3), x, g, q, groups


def test_group_removal_and_boundary():
    _, _, g, q, groups = fixture()
    cells, owner, active = h.masks(g, q, groups)
    np.testing.assert_array_equal(owner, [0, 0, 1])
    np.testing.assert_array_equal(cells, [[0, 0], [1, 0]])
    # All registered queries affect the mask, including the second in cell zero.
    np.testing.assert_array_equal(active, [[0, 0, 0, 1], [0, 0, 1, 1]])
    q[0, 0] = -0.001
    g[3, 0] = 0.25
    cells, _, active = h.masks(g, q, groups)
    assert cells[0, 0] == -1
    assert active[1, 3]  # 100 km exactly is retained


def test_full_history_and_paired_skips():
    ts, x, g, q, groups = fixture()
    model = Fake().eval()
    cells, owner, active = h.masks(g, q, groups)
    ok = h.available(x, active)
    pred = h.predict(model, ts, x, g, q, owner, active, ok)
    assert pred.shape == (2, 3, 3, 7)
    np.testing.assert_allclose(pred[0, 0, :, 0], [15, 165, 365], atol=1e-4)
    np.testing.assert_allclose(pred[1, 0, :, 0], [8, 158, 362], atol=1e-4)
    assert np.isnan(pred[:, 1]).all()
    # The only valid observation was 336 hours ago.
    np.testing.assert_allclose(pred[1, 2, :, 0], [32, 182, 382], atol=1e-4)
    assert len(model.calls) == 1 + len(cells)
    assert model.calls[1] == (2, [False, False, False, True], [0, 2])


def test_empty_and_partial_support():
    ts, x, g, q, groups = fixture()
    x[2] = np.nan
    x[1, 2, -10] = 99
    _, owner, active = h.masks(g, q, groups)
    model = Fake().eval()
    pred = h.predict(model, ts, x, g, q, owner, active, h.available(x, active))
    assert np.isnan(pred[:, 2]).all() and np.isnan(pred[:, 1, :2]).all()
    assert np.isfinite(pred[:, 1, 2]).all()
    assert all(2 not in row[2] for row in model.calls)


def test_output_scope():
    with pytest.raises(ValueError):
        h.run(["111"], h.HERE.parent, None)
    with pytest.raises(ValueError):
        h.run(["candidate"], h.WORK, None)


def test_monitor_windows_and_horizons(monkeypatch):
    hours = np.arange(429528 - 336, 429528 + 200)
    origins = np.arange(429528, 429528 + 180)
    cfg = dict(
        origins=origins,
        monitor_indices=list(range(0, 144, 3)),
        split=dict(
            fit=list(range(908)), layouts={f"{i}_0.2": list(range(i, i + 182)) for i in range(3)}
        ),
    )
    geo = dict(
        train=np.zeros((908, 8)),
        dev=np.zeros((223, 8)),
        train_groups=np.arange(908) % 891,
        train_ids=np.arange(908),
        dev_ids=np.arange(908, 1131),
    )
    meta = h.pd.DataFrame(
        dict(
            station=np.arange(1131),
            role=["train"] * 908 + ["dev"] * 223,
            physical_group=np.arange(1131),
        )
    )
    data = {"hours.npy": hours, "geometry.npz": nullcontext(geo)}
    for name, n in (("train", 908), ("dev", 223)):
        data[name + ".npy"] = np.broadcast_to(hours[:, None, None], (len(hours), n, 1))
    monkeypatch.setattr(h, "read", lambda p: cfg)
    monkeypatch.setattr(h.pd, "read_csv", lambda p, **kwargs: meta)
    monkeypatch.setattr(h.np, "load", lambda p, **kwargs: data[p.name])
    for _, ts, x, _, _, _, y in h.panels():
        np.testing.assert_array_equal(ts, origins[cfg["monitor_indices"]])
        assert x.shape == (48, 182, 337) and y.shape == (48, 223, 7)
        np.testing.assert_array_equal(x[:, 0], ts[:, None] + np.arange(-336, 1))
        np.testing.assert_array_equal(y[:, 0], ts[:, None] + np.arange(7))


def test_checkpoint_only_reuses_matching_inputs(monkeypatch):
    model = Fake().eval()
    key = h.model_stamp(model)
    assert key == h.model_stamp(Fake().eval())
    model.offset.data.fill_(1)
    assert key != h.model_stamp(model)
    packet = {"key": "abc", "pred": np.array([1.0])}
    path = Mock()
    path.exists.return_value = True
    monkeypatch.setattr(h.np, "load", lambda p: nullcontext(packet))
    np.testing.assert_array_equal(h.cached(path, "abc", None, None), packet["pred"])
    with pytest.raises(ValueError, match="Changed inputs"):
        h.cached(path, "different", None, None)


def test_scored_output_and_pairing(monkeypatch):
    ts, x, g, q, groups = fixture()
    y = np.broadcast_to(1000 * q[None, :, 0:1], (3, 3, 7)).copy()
    y[0, 1] = np.nan
    panel = [("layout", ts, x, g, q, groups, y)]
    results = {}
    monkeypatch.setattr(h, "panels", lambda: panel)
    monkeypatch.setattr(h, "digest", lambda p: "synthetic")
    monkeypatch.setattr(h, "cached", lambda path, key, model, args: h.predict(model, *args))
    monkeypatch.setattr(h, "dump", lambda p, x: results.update({p.stem: x}))
    monkeypatch.setattr(h, "table", lambda p, x: results.update({p.stem: x}))

    def build(tag, seed):
        model = Fake().eval()
        model.offset.data.fill_(int(seed == 42) + (tag != "111"))
        return model

    h.run(["111", "b"], h.WORK / "synthetic", build)
    assert results["holes"]["skipped"] == 2
    assert results["hole_support"].no_recent.sum() == 4
    scores = results["hole_means"].set_index(["model", "mask"])
    ref = results["hole_members"].query("model=='111' and seed==17 and mask=='hole'")
    left = np.sqrt((8**2 + 32**2) / 2)
    right = np.sqrt((12**2 + 32**2) / 2)
    np.testing.assert_allclose(ref.now, (left + 32 + right) / 3, atol=1e-4)
    assert scores.at[("b", "hole"), "now_vs_111"] > 0
    assert scores.at[("111", "hole"), "now_vs_intact"] < 0
