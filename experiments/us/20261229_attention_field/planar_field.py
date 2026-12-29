"""Paired Gaussian experiments. No imports from the project data loaders."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.special import softmax

HOURS = np.array([-24, *range(-12, 1)])
LEADS = np.arange(7)
SCALES = (60, 135)
TRAIN_SPEEDS = (0, 12, 24)
SPEEDS = (0, 12, 18, 24)
# The stationary class has one direction, indexed by zero.
AXES = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]])
OPPOSITE = np.array([0, 2, 1, 4, 3])
NETWORKS = ("even", "thin", "cluster")
GAPS = ("dispersed", "contiguous")
DISTANCE = np.array([20., 50., 90., 160.])
MEAN, STD, NOISE = 80., 20., 2.
MODES = 64
# Quadrature points determine the *actual* Gaussian covariance, not random
# features redrawn at each episode. Every location has exactly unit norm.
_i = np.arange(MODES, dtype=float) + 0.5
_a = np.pi * _i * (3 - np.sqrt(5))
FREQ = (np.sqrt(-2 * np.log(_i / MODES))[:, None]
        * np.stack((np.cos(_a), np.sin(_a)), axis=-1))


def basis(xy, hours, length, speed, direction):
    """[location, time, latent coefficient], before instrument noise."""
    source = xy[:, None, :] - hours[None, :, None] * (speed * AXES[direction])
    phase = (source / length) @ FREQ.T
    return np.concatenate([np.cos(phase), np.sin(phase)], axis=-1) * (STD / np.sqrt(MODES))


def pairs(a):
    """Difference of the paired queries along the penultimate dimension."""
    return a[..., ::2, :] - a[..., 1::2, :]


@dataclass(frozen=True)
class Layout:
    xy: np.ndarray
    q: np.ndarray
    mask: np.ndarray


def layout(template, network, gap):
    rng = np.random.default_rng([1771, template])
    y, x = np.indices((4, 6)).reshape(2, -1)
    jitter = rng.uniform(-0.38, 0.38, (24, 2))
    even = (np.stack((x, y), axis=1) + 0.5 + jitter) * [80, 120] - 240
    centre = np.stack((x // 3, y // 2), axis=1) * 240 - 120
    # Move all stations towards their quadrant centre without moving targets.
    cluster = centre + 0.38 * (even - centre)
    xy = cluster if network == "cluster" else even
    middle = rng.uniform(-155, 155, (4, 2))
    angle = rng.uniform(0, 2 * np.pi, 4)
    offset = 0.5 * DISTANCE[:, None] * np.stack([np.cos(angle), np.sin(angle)], axis=1)
    q = np.stack([middle + offset, middle - offset], axis=1).reshape(8, 2)
    ages = rng.permutation([0] * 16 + [1] * 4 + [2] * 4)
    mask = -HOURS[None, :] >= ages[:, None]
    # Missing 4 of lags 3..12 with no change to the most recent report.
    if gap == "contiguous":
        absent = rng.integers(3, 10, size=(24, 1)) + np.arange(4)
    elif gap == "dispersed":
        # Spacings are at least two hours, using a bijection to 4/7 subsets.
        absent = np.array([np.sort(rng.choice(7, 4, replace=False)) for _ in ages])
        absent += 3 + np.arange(4)
    elif gap == "snapshot":
        mask[:, :-1] = False
    else:
        raise ValueError(gap)
    if gap != "snapshot":
        mask[np.arange(24)[:, None], len(HOURS) - 1 - absent] = False
    if network == "thin":
        mask[(x + y) % 2 == 1] = False
    if network not in NETWORKS:
        raise ValueError(network)
    return Layout(xy, q, mask)


@dataclass(frozen=True)
class Draw:
    z: np.ndarray
    obs_noise: np.ndarray
    target_noise: np.ndarray
    direction: np.ndarray
    issue: np.ndarray


def draw(rng, n):
    return Draw(rng.standard_normal((n, 2 * MODES)),
                rng.normal(0, NOISE, (n, 24, len(HOURS))),
                rng.normal(0, NOISE, (n, 8, 7)),
                rng.integers(1, 5, n), rng.integers(410000, 430000, n))


@dataclass(frozen=True)
class Sample:
    obs: np.ndarray
    latent: np.ndarray
    noisy: np.ndarray
    direction: np.ndarray
    issue: np.ndarray


def observe(grid, latent, length, speed, reverse=False):
    """Reuse one latent draw across layouts, masks, and velocity interventions."""
    direction = (OPPOSITE[latent.direction] if reverse else latent.direction).copy()
    if speed == 0:
        direction.fill(0)
    obs = np.zeros_like(latent.obs_noise)
    f = np.zeros_like(latent.target_noise)
    for d in np.unique(direction):
        rows = direction == d
        for out, xy, time in [(obs, grid.xy, HOURS), (f, grid.q, LEADS)]:
            b = basis(xy, time, length, speed, d).reshape(-1, 2 * MODES)
            out[rows] = (latent.z[rows] @ b.T).reshape((-1,) + out.shape[1:])
    # Condition exactly on the float32 information available to the network.
    obs = np.where(grid.mask, obs + latent.obs_noise + MEAN, np.nan).astype(np.float32)
    return Sample(obs, f + MEAN, f + latent.target_noise + MEAN, direction, latent.issue)


def gaussian_condition(a, y, b, noise=NOISE):
    """Exact Gaussian condition for centred observations and linear targets.

    a: visible-feature matrix. y: batch x visible. b: targets x features.
    Return log likelihood up to a state-independent constant, E[bz|y],
    and Var[bz|y]. Noise is independent across different measured reports.
    """
    cov = a @ a.T
    cov.flat[::len(cov) + 1] += noise ** 2
    chol = cholesky(cov, lower=True, check_finite=False)
    cross = solve_triangular(chol, a @ b.T, lower=True, check_finite=False)
    z = solve_triangular(chol, y.T, lower=True, check_finite=False).T
    loglike = -np.log(chol.diagonal()).sum() - 0.5 * (z * z).sum(1)
    variance = (b * b).sum(1) - (cross * cross).sum(0)
    if variance.min() < -1e-7:
        raise ArithmeticError("covariance lost positive semidefiniteness")
    return loglike, z @ cross, np.maximum(variance, 0)


def states(speeds=SPEEDS):
    for length, speed in product(SCALES, speeds):
        directions = (0,) if speed == 0 else (1, 2, 3, 4)
        for d in directions:
            yield (length, speed, d), 1. / (len(SCALES) * len(speeds) * len(directions))


@dataclass(frozen=True)
class Posterior:
    mean: np.ndarray
    point_variance: np.ndarray
    pair_variance: np.ndarray
    known_direction: np.ndarray
    direction_prob: np.ndarray


def condition(grid, obs, direction, speeds=SPEEDS, noise=NOISE):
    """The privileged direction is used only for the separate known-direction read."""
    if not np.array_equal(np.isfinite(obs), np.broadcast_to(grid.mask, obs.shape)):
        raise ValueError("oracle and model must use the same mask")
    y = obs[:, grid.mask].astype(float) - MEAN
    logs, classes, moments, variances = [], [], [], []
    n = len(y)
    for (length, speed, d), prior in states(speeds):
        a = basis(grid.xy, HOURS, length, speed, d)[grid.mask]
        b = basis(grid.q, LEADS, length, speed, d)
        diff = b[::2] - b[1::2]
        targets = np.concatenate((b, diff), axis=0).reshape(-1, b.shape[-1])
        ll, mu, var = gaussian_condition(a, y, targets, noise)
        logs.append(ll + np.log(prior))
        classes.append(d)
        moments.append(mu)
        variances.append(var)
    logs = np.stack(logs, axis=1)
    classes = np.asarray(classes)
    mu = np.stack(moments, axis=1)
    prob = softmax(logs, axis=1)
    mean = np.einsum("nk,nkj->nj", prob, mu)
    v = prob @ np.stack(variances)
    v += np.einsum("nk,nkj->nj", prob, (mu - mean[:, None]) ** 2)
    weights = softmax(np.where(classes[None] == direction[:, None], logs, -np.inf), axis=1)
    if not np.isfinite(weights).all():
        raise ValueError("invalid privileged direction")
    kd = np.einsum("nk,nkj->nj", weights, mu)
    # Last four queries encode the paired differences for conditional variance.
    shape = (n, len(grid.q), len(LEADS))
    sl = len(grid.q) * len(LEADS)
    return Posterior(mean[:, :sl].reshape(shape) + MEAN,
                     v[:, :sl].reshape(shape), v[:, sl:].reshape(n, -1, 7),
                     kd[:, :sl].reshape(shape) + MEAN, prob @ np.eye(5)[classes])


def mixed_samples(template, network, gap, split, seed, n):
    """One split-specific, independently drawn training or monitoring block."""
    if split not in ("train", "monitor"):
        raise ValueError(split)
    rng = np.random.default_rng([seed, 200 if split == "train" else 300, template,
                                 NETWORKS.index(network), GAPS.index(gap)])
    grid = layout(template, network, gap)
    lengths = rng.choice(SCALES, n)
    speeds = rng.choice(TRAIN_SPEEDS, n)
    batches = []
    for length, speed in product(SCALES, TRAIN_SPEEDS):
        count = np.count_nonzero((lengths == length) & (speeds == speed))
        if count:
            batches.append(observe(grid, draw(rng, count), length, speed))
    return grid, Sample(*(np.concatenate([getattr(b, name) for b in batches], axis=0)
                          for name in Sample.__annotations__))
