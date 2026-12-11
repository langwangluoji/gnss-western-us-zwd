"""Unit tests for controlled MeteoHybrid + query_clock (+512 params) ablation."""
import pytest
import torch
from gnss_field.ground_field.model import ForecastRequest
from gnss_field.ground_field.v25 import MeteoHybrid, MeteoObservation


def _dummy_inputs(batch=1, stations=4, time_steps=16, queries=5, leads=(0., 6.), target_hours=None):
    torch.manual_seed(123)
    tokens = torch.randn(batch, stations, time_steps, 10)
    tokens[..., 1] = 1.0
    meteo = torch.randn(batch, stations, time_steps, 6)
    geometry = torch.randn(batch, stations, 8) * 0.2
    mask = torch.ones(batch, stations, dtype=torch.bool)
    obs = MeteoObservation(tokens=tokens, geometry=geometry, station_mask=mask, meteo=meteo)
    qgeo = torch.randn(batch, queries, 8) * 0.2
    lead_t = torch.tensor(leads, dtype=torch.float32)
    if target_hours is None:
        target_hours = 430000 + lead_t.long()[None].expand(batch, -1)
    req = ForecastRequest(geometry=qgeo, leads=lead_t, keys=tuple(f'Q{i}' for i in range(queries)), target_hours=target_hours)
    return obs, req


def test_tp_clock_exact_param_delta_and_gradients():
    torch.manual_seed(17)
    base = MeteoHybrid(meteo=True, query_clock=False)
    torch.manual_seed(17)
    clk = MeteoHybrid(meteo=True, query_clock=True)
    delta = sum(p.numel() for p in clk.parameters()) - sum(p.numel() for p in base.parameters())
    assert delta == 512

    obs, req = _dummy_inputs()
    pred = clk(obs, req)
    assert pred.mean.shape == (1, 5, 2)
    assert torch.isfinite(pred.mean).all()
    loss = pred.mean.square().mean()
    loss.backward()
    assert clk.clock_projection.weight.grad is not None
    assert torch.isfinite(clk.clock_projection.weight.grad).all()
    assert clk.clock_projection.weight.grad.abs().max() > 0


def test_tp_clock_target_hour_sensitivity_with_zero_stations():
    torch.manual_seed(17)
    clk = MeteoHybrid(meteo=True, query_clock=True).eval()
    obs, req = _dummy_inputs()
    obs.station_mask.zero_()
    with torch.no_grad():
        mu_base = clk(obs, req).mean
        req_diurnal = ForecastRequest(req.geometry, req.leads, req.keys, req.target_hours + 6)
        req_seasonal = ForecastRequest(req.geometry, req.leads, req.keys, req.target_hours + 180 * 24)
        mu_diurnal = clk(obs, req_diurnal).mean
        mu_seasonal = clk(obs, req_seasonal).mean
    assert (mu_diurnal - mu_base).abs().max() > 1e-4
    assert (mu_seasonal - mu_base).abs().max() > 1e-4


def test_tp_clock_query_permutation_and_subset_invariance():
    torch.manual_seed(17)
    clk = MeteoHybrid(meteo=True, query_clock=True).eval()
    obs, req = _dummy_inputs(queries=6)
    perm = torch.tensor([3, 0, 5, 1, 4, 2])
    req_perm = ForecastRequest(req.geometry[:, perm], req.leads, tuple(req.keys[i] for i in perm.tolist()), req.target_hours)
    sub = [1, 4]
    req_sub = ForecastRequest(req.geometry[:, sub], req.leads, tuple(req.keys[i] for i in sub), req.target_hours)
    with torch.no_grad():
        mu_ref = clk(obs, req).mean
        mu_perm = clk(obs, req_perm).mean
        mu_sub = clk(obs, req_sub).mean
    torch.testing.assert_close(mu_perm, mu_ref[:, perm], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(mu_sub, mu_ref[:, sub], rtol=1e-5, atol=1e-5)


def test_tp_clock_requires_target_hours():
    torch.manual_seed(17)
    clk = MeteoHybrid(meteo=True, query_clock=True)
    obs, req = _dummy_inputs()
    req_missing = ForecastRequest(req.geometry, req.leads, req.keys, target_hours=None)
    with pytest.raises(ValueError):
        clk(obs, req_missing)
