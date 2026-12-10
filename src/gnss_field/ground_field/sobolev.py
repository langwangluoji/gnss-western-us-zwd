"""Graph pair-difference supervision on normalized ZWD (not analytic derivatives)."""
import torch


def mean_objective(prediction, target, mask, geometry, spatial_weight=0.):
    valid = mask & torch.isfinite(target)
    mse = (prediction[valid]-target[valid]).square().mean() if valid.any() else prediction.sum()*0
    return mse if spatial_weight == 0 else mse + spatial_weight*pair_difference_loss(prediction, target, valid, geometry)


def pair_difference_loss(prediction, target, mask, geometry, radius_km=150.):
    """Weighted mean over unique valid station/horizon pairs; xy units are Mm.

    Values must use the same training-only ZWD standard deviation. Height is
    deliberately not part of the edge distance. No edges yields differentiable zero.
    """
    n = prediction.shape[-2]
    i, j = torch.triu_indices(n, n, offset=1, device=prediction.device)
    distance = torch.linalg.vector_norm(geometry[..., i, :2] - geometry[..., j, :2], dim=-1) * 1000
    valid = mask & torch.isfinite(target)
    edges = valid[..., i, :] & valid[..., j, :] & ((distance > 0) & (distance <= radius_km))[..., None]
    residual = prediction - torch.where(valid, target, torch.zeros_like(target))
    delta = residual[..., i, :] - residual[..., j, :]
    weights = (1 / (1 + (distance / 50).square()))[..., None].expand_as(delta)
    numerator = (delta[edges].square() * weights[edges]).sum()
    return numerator / weights[edges].sum().clamp_min(1e-8)
