from dataclasses import replace

import pytest
import torch

from gnss_field.ground_field.model import ForecastRequest
from gnss_field.ground_field.v3 import StationGraphField, StationHistory, window_tokens


def case(channels=1, **kwargs):
    torch.manual_seed(317)
    model = StationGraphField(
        [80, 280, 900][:channels], [40, 10, 100][:channels], width=16, rank=4, **kwargs
    )
    raw = torch.randn(2, 12, 168, channels) * model.std + model.mean
    raw[1] = torch.nan
    obs = StationHistory(
        raw,
        torch.randn(2, 12, 8) * 0.1,
        torch.ones(2, 12, dtype=torch.bool),
        torch.tensor([400000, 400001]),
    )
    q = torch.randn(2, 3, 8) * 0.1
    req = ForecastRequest(q, torch.tensor([0.0, 3.0, 6.0]), ("a", "b", "c"))
    return model, obs, req


@pytest.mark.parametrize("graph", ["direct", "local", "uniform", "both"])
def test_station_permutation_and_no_data(graph):
    model, o, r = case(graph=graph)
    p, info = model(o, r, True)
    assert p.support.tolist() == [12, 0]
    assert torch.isfinite(p.mean).all() and not info["time"][1].any()
    idx = torch.randperm(12)
    changed = replace(o, values=o.values[:, idx], geometry=o.geometry[:, idx])
    torch.testing.assert_close(p.mean, model(changed, r).mean, atol=1e-5, rtol=1e-5)
    assert (info["space"][..., 1] <= info["space"][..., 0]).all()
    p.mean.square().mean().backward()
    assert all(torch.isfinite(t.grad).all() for t in model.parameters() if t.grad is not None)


def test_short_window_does_not_use_older_records():
    model, o, r = case(3, windows=(6,))
    before = model(o, r).mean
    o.values[:, :, :-6] = torch.nan
    torch.testing.assert_close(model(o, r).mean, before)
    for window, n in zip((6, 24, 168, 720), (6, 24, 48, 71)):
        tok, _ = window_tokens(o.values, o.issue, window, model.mean, model.std)
        assert tok.shape == (2, 12, n, 16)
        assert torch.isfinite(tok).all()


def test_duplicate_and_subset():
    model, o, r = case(3, physics="dynamic")
    p = model(o, r)
    rep = replace(
        r, geometry=r.geometry[:, [2, 0, 2]], keys=("c", "a", "c"), leads=torch.tensor([6.0, 6.0])
    )
    pred = model(o, rep)
    torch.testing.assert_close(pred.mean, p.mean[:, [2, 0, 2], 2:].expand(-1, -1, 2))
    draws = pred.sample(5)
    torch.testing.assert_close(draws[:, :, 0], draws[:, :, 2])
    torch.testing.assert_close(draws[..., 0], draws[..., 1])
    with pytest.raises(ValueError):
        model(o, replace(r, keys=("a", "a", "c")))


@pytest.mark.parametrize("physics", ["free", "fixed", "dynamic"])
def test_shared_physics_and_probability(physics):
    model, o, r = case(3, physics=physics)
    before, info = model(o, r, True)
    assert not info["correction"].any()
    torch.testing.assert_close(info["height_km"], torch.full_like(info["height_km"], 2.0))
    model.set_stage("physics")
    opt = torch.optim.AdamW([v for v in model.parameters() if v.requires_grad], lr=0.01)
    for _ in range(2):
        opt.zero_grad()
        model(o, r).mean.square().mean().backward()
        opt.step()
    after, info = model(o, r, True)
    assert info["correction"][0].abs().sum() > 0 and not info["correction"][1].any()
    torch.testing.assert_close(after.mean.diff(), before.mean.diff())
    model.set_stage("factor")
    cov = after.covariance()
    assert torch.linalg.eigvalsh(cov).min() > -1e-5
    torch.testing.assert_close(
        cov.diagonal(dim1=-2, dim2=-1),
        (torch.nn.functional.softplus(model.scale(after.features).squeeze(-1)) + 0.02) ** 2,
    )
    assert all(name.startswith("factor.") for name, t in model.named_parameters() if t.requires_grad)


def test_masked_station_is_invisible():
    model, o, r = case(3, physics="dynamic", adaptive_time=False, spatial="equal")
    o.station_mask[:, 0] = False
    a = model(o, r).mean
    o.geometry[:, 0] = torch.nan
    o.values[:, 0] = 123456.0
    torch.testing.assert_close(model(o, r).mean, a)
    with pytest.raises(ValueError):
        model(o, replace(r, target_hours=torch.zeros(2, 3)))


def test_graph_dataset_split_and_causal_slice(tmp_path):
    import numpy as np
    from gnss_field.ground_field.v3 import GraphDataset

    (tmp_path / "normalization.json").write_text('{"mean":[0],"std":[1]}')
    np.save(tmp_path / "hours.npy", np.arange(100, 120))
    values = np.arange(60, dtype="f4").reshape(20, 3, 1)
    for name in ("train", "dev"):
        np.save(tmp_path / (name + ".npy"), values)
    np.savez(
        tmp_path / "geometry.npz",
        train=np.zeros((3, 8), dtype="f4"),
        train_ids=["a", "b", "c"],
        train_groups=[0, 1, 2],
    )
    ds = GraphDataset(tmp_path, [0, 1], [0.0], [1.0])
    o, r, y, m = ds.batch(110, [0], [1], history=6, leads=(0, 6))
    assert o.values.flatten().tolist() == [15.0, 18.0, 21.0, 24.0, 27.0, 30.0]
    assert y.flatten().tolist() == [31.0, 49.0] and m.all()
    with pytest.raises(PermissionError):
        ds.batch(110, [2], [0])
    with pytest.raises(ValueError):
        ds.batch(110, [0], [0])
    ds = GraphDataset(tmp_path, [0, 1], [0.0], [1.0], calibration=[2])
    _, _, cy, _ = ds.batch(110, [0], [2], role="calibration", leads=(0, 6))
    assert cy.flatten().tolist() == [32.0, 50.0]
    with pytest.raises(PermissionError):
        ds.batch(110, [0], [2])
    with pytest.raises(PermissionError):
        ds.batch(110, [2], [1], role="calibration")
    with pytest.raises(ValueError):
        GraphDataset(tmp_path, [0, 1], [0.0], [1.0], calibration=[1])
