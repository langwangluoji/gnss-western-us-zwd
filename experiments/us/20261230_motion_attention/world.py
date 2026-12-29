"""Full-rank moving fields. Only synthetic coordinates, times and measurements."""

from dataclasses import dataclass
from itertools import product
from pathlib import Path
import hashlib
import json

import numpy as np
from scipy.linalg import cholesky, cho_solve, solve_triangular
from scipy.special import expit

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "artifacts" / "ground_field_v2" / "motion_attention"
PRIOR = HERE.parent / "20261229_attention_field"
PLAN = json.loads((HERE / "protocol.json").read_text(encoding="utf8"))
HOURS = np.arange(-12, 1)
LEADS = np.arange(7)
LAYOUTS = ("line", "narrow", "open", "cluster")
GAPS = ("block", "spread")
CASES = tuple(product(LAYOUTS, GAPS))
MEAN, SD, NOISE = 80.0, 20.0, 3.0
VELOCITY = np.array([18.0, 0.0])
STRESS = {
    "diagonal": (np.full(2, 18.0 / np.sqrt(2)), 12.0),
    "short": (VELOCITY, 4.0),
    "still": (np.zeros(2), 12.0),
    "fast": (np.array([27.0, 0.0]), 12.0),
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n",
        encoding="utf8",
    )
    tmp.replace(path)


def lock(path, data):
    if path.exists():
        if json.loads(path.read_text(encoding="utf8")) != data:
            raise ValueError(f"Inputs changed at {path}")
    else:
        write_json(path, data)
    return sha(path)


def spacetime(x, t):
    return np.column_stack((x.repeat(len(t), 0), np.tile(t, len(x))))


@dataclass(frozen=True)
class Grid:
    xy: np.ndarray
    q: np.ndarray
    mask: np.ndarray

    def locations(self, visible=True):
        pos = spacetime(self.xy, HOURS)
        if visible:
            pos = pos[self.mask.ravel()]
        return pos, spacetime(self.q, LEADS)


def layout(template, name, gap, width=None):
    if name not in LAYOUTS or gap not in (*GAPS, "now", "single"):
        raise ValueError((name, gap))
    rng = np.random.default_rng([39141, template])
    ij = np.indices((4, 4)).reshape(2, -1).T
    xy = 90 * (ij + rng.uniform(0.08, 0.92, (16, 2))) - 180
    if name == "cluster":
        xy = 0.35 * xy + 0.65 * (180 * (ij // 2) - 90)
    xy[:, 0] *= (
        dict(zip(LAYOUTS, [0.0, 0.1, 1.0, 1.0]))[name] if width is None else width
    )
    centre = np.column_stack(([0, 45, 90, -135], rng.uniform(-115, 115, 4)))
    angle = np.r_[np.pi / 2, rng.uniform(0, 2 * np.pi, 3)]
    arm = (
        0.5
        * np.array([20, 20, 50, 90])[:, None]
        * np.stack([np.cos(angle), np.sin(angle)], 1)
    )
    arm[0, 0] = 0
    q = np.stack((centre + arm, centre - arm), 1).reshape(8, 2)
    age = rng.permutation([0] * 8 + [1] * 4 + [2] * 4)
    phase = rng.permutation(np.tile(np.arange(8), 2))
    mask = -HOURS[None, :] >= age[:, None]
    if gap == "now":
        mask[:, :-1] = False
    elif gap == "single":
        mask[1:] = False
    else:
        offset = (-HOURS[None, :] - 3 - phase[:, None]) % 8
        hole = offset < 4 if gap == "block" else offset % 2 == 0
        mask &= ~(hole & (-HOURS >= 3) & (-HOURS <= 10))
    # Use exactly the float32 model coordinates for the known-law estimates.
    return Grid(*[(z / 1000).astype("f4").astype(float) * 1000 for z in (xy, q)], mask)


def covariance(first, second, velocity=VELOCITY, tau=12.0):
    delta = first[:, None, :] - second[None, :, :]
    dt = delta[..., 2]
    dx = delta[..., 0] - dt * velocity[0]
    dy = delta[..., 1] - dt * velocity[1]
    d = np.sqrt(3.0) / 85.0 * np.sqrt(dx * dx + dy * dy)
    return SD**2 * (1 + d) * np.exp(-d - np.abs(dt) / tau)


def blocks(grid, velocity=VELOCITY, tau=12.0, visible=True):
    x, y = grid.locations(visible)
    c = covariance(x, x, velocity, tau)
    c.flat[:: len(c) + 1] += NOISE**2
    return c, covariance(y, x, velocity, tau), covariance(y, y, velocity, tau)


@dataclass(frozen=True)
class Sample:
    obs: np.ndarray
    target: np.ndarray
    sign: np.ndarray
    issue: np.ndarray


def draw(grid, seed, n, velocity=VELOCITY, tau=12.0):
    """The same seed on different masks acts on the same complete realization."""
    rng = np.random.default_rng(seed)
    sign = np.tile([1, -1], (n + 1) // 2)[:n] * rng.choice([-1, 1])
    issue = np.repeat(rng.integers(410000, 430000, (n + 1) // 2, dtype=np.int64), 2)[:n]
    z = rng.standard_normal((n, 16 * 13 + 8 * 7))
    joint = np.empty_like(z)
    for s in (1, -1):
        c, b, t = blocks(grid, s * velocity, tau, False)
        root = cholesky(np.block([[c, b.T], [b, t]]), lower=True)
        rows = sign == s
        joint[rows] = z[rows] @ root.T
    obs = np.where(grid.mask, joint[:, :208].reshape(n, 16, 13) + MEAN, np.nan)
    return Sample(obs.astype("f4"), joint[:, 208:].reshape(n, 8, 7) + MEAN, sign, issue)


def training_cases(seed, monitor=False):
    templates = range(100, 102) if monitor else range(64)
    n_total = 128 if monitor else PLAN["fitting"]["steps"] * PLAN["fitting"]["batch"]
    n, r = divmod(n_total, len(templates) * len(CASES))
    for j, (template, (geo, gap)) in enumerate(product(templates, CASES)):
        grid = layout(template, geo, gap)
        batch = draw(grid, [39591, seed, int(monitor), j], n + int(j < r))
        yield grid, batch


def order(seed, n, monitor=False):
    return np.random.default_rng([61043, seed, int(monitor)]).permutation(n)


def evaluation_cases(stress=False):
    shifts = STRESS if stress else {"main": (VELOCITY, 12.0)}
    templates = range(300, 308) if stress else range(200, 224)
    conditions = CASES[4:] if stress else CASES
    for name, (v, tau) in shifts.items():
        for template, (geo, gap) in product(templates, conditions):
            grid = layout(template, geo, gap)
            batch = draw(grid, [80061, template], 64 if stress else 128, v, tau)
            yield (name, template, geo, gap), grid, batch, v, tau


def difference(x):
    return x[..., ::2, :] - x[..., 1::2, :]


def reports(grid, obs):
    if not np.array_equal(np.isfinite(obs), np.broadcast_to(grid.mask, obs.shape)):
        raise ValueError("mask mismatch")
    return obs[:, grid.mask].astype(float) - MEAN


@dataclass(frozen=True)
class Filter:
    root: np.ndarray
    weights: np.ndarray
    var: np.ndarray
    dvar: np.ndarray

    def logp(self, y):
        a = solve_triangular(self.root, y.T, lower=True, check_finite=False)
        return -0.5 * (a * a).sum(0) - np.log(self.root.diagonal()).sum()

    def mean(self, y):
        return (y @ self.weights.T).reshape(len(y), 8, 7)


def filter_from(c, b, t):
    root = cholesky(c, lower=True)
    w = cho_solve((root, True), b.T).T
    v = t - w @ b.T
    a = np.arange(56).reshape(8, 7)[::2]
    var = v.diagonal().reshape(8, 7)
    dvar = var[::2] + var[1::2] - 2 * v[a, a + 7]
    if min(var.min(), dvar.min()) < -1e-8:
        raise ArithmeticError("invalid variance")
    return Filter(root, w, var, dvar)


def conditional(grid, obs, velocity=VELOCITY, tau=12.0):
    """All predictions here are centered. No simulated sign or target required."""
    y = reports(grid, obs)
    plus, minus = [blocks(grid, s * velocity, tau) for s in (1, -1)]
    fp, fm = filter_from(*plus), filter_from(*minus)
    linear = filter_from(*[(a + b) / 2 for a, b in zip(plus, minus)])
    p = expit(fp.logp(y) - fm.logp(y))
    a, b = fp.mean(y), fm.mean(y)
    return p, a, b, b + p[:, None, None] * (a - b), linear.mean(y), fp, fm, linear
