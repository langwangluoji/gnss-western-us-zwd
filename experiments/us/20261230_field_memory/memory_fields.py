"""Controlled two-candidate probe plus full-grid conditional risks. No real observations."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ART = HERE.parents[2] / "artifacts" / "field_memory"
PRIOR = HERE.parent / "20261230_motion_attention"
sys.path.insert(0, str(PRIOR))
import world  # noqa: E402

GROUPS = {"train": range(21000, 21064), "cal": range(21100, 21116),
          "pilot": range(21200, 21248)}
LAWS = ("M", "G", "static", "diffusion", "source")


def file_sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, v):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(v, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf8")


def probe(law, group, n):
    """Return A-, A+, B, Y (in units of 20 mm) and coordinates, all query-relative."""
    if law not in ("M", "G"):
        raise ValueError(law)
    ids = list(GROUPS[group])
    out, geo = [], []
    for k in ids:
        rng = np.random.default_rng([49521, k])
        d, b = rng.uniform(14, 22), rng.uniform(31, 41)
        s = np.where(np.arange(n) % 2, -1., 1.)
        # Construct for B on the right, reflect the entire trajectory in half the rows.
        x, age = np.array([-d, d, b, 0.]), np.array([-1., -1., 0., 0.])
        cov = []
        for direction in (1., -1.):
            u = x - 18 * direction * age
            h = np.sqrt(3.) * abs(u[:, None] - u) / 20
            K = (1 + h) * np.exp(-h - abs(age[:, None] - age) / 12)
            cov.append(K + np.diag([.15 ** 2] * 3 + [0.]))
        z = rng.normal(size=(n, 4))
        sign = rng.integers(2, size=n)
        a = np.where(sign[:, None], z @ np.linalg.cholesky(cov[0]).T,
                     z @ np.linalg.cholesky(cov[1]).T)
        if law == "G":
            a = z @ np.linalg.cholesky(np.mean(cov, axis=0)).T
        a[s < 0, :2] = a[s < 0, :2][:, ::-1]
        out.append(a)
        geo.append(np.stack((-d + s*0, d + s*0, b*s), axis=1) / 20)
    return np.concatenate(out).astype("f4"), np.concatenate(geo).astype("f4")


def covariance(points, law):
    """Latent covariance; heat evolution from Gaussian random initial condition."""
    if law in ("M", "G"):
        cs = [world.covariance(points, points, sign * world.VELOCITY) for sign in (1, -1)]
        return cs if law == "M" else [np.mean(cs, axis=0)]
    delta = points[:, None, :] - points
    r2 = (delta[:, :, :2] ** 2).sum(-1)
    if law == "static":
        return [400 * np.exp(-r2 / (2*85**2))]
    if law not in ("diffusion", "source"):
        raise ValueError(law)
    # In 2D the heat semigroup adds 2*kappa*(s+t) to the initial length squared.
    t = points[:, 2] + 12
    spread = 85**2 + 2*125*(t[:, None] + t)
    c = 400 * 85**2 / spread * np.exp(-.5 * r2 / spread)
    if law == "source":
        # Signed local Gaussian forcing, exponentially decorrelating in time.
        c += 144 * np.exp(-.5 * r2 / 28**2 - np.abs(delta[:, :, 2]) / 1.5)
    return [c]


def grid_probe(law, template, layout, gap, n):
    grid = world.layout(template, layout, gap)
    coords = world.spacetime(grid.xy, world.HOURS)
    points = np.vstack([coords, np.c_[grid.q[2:], np.zeros(6)]])
    cs = covariance(points, law)
    obs = grid.mask.ravel()
    for c in cs:
        c[np.arange(len(obs)), np.arange(len(obs))] += world.NOISE**2
    # Sample only the full visible records, then mask them. Conditional risk uses
    # E_s Var(Y|X,s) exactly plus the average posterior sign ambiguity.
    visible = np.flatnonzero(obs)
    age = coords[visible, 2]
    y = np.arange(len(coords), len(points))
    if law == "M":
        rng = np.random.default_rng([530012, template])
        z = rng.standard_normal((n, len(visible)))
        full = np.vstack([z[i::2] @ np.linalg.cholesky(c[np.ix_(visible,visible)]).T
                          for i, c in enumerate(cs)])
    risks = []
    for early, late in ((0,0), (0,1), (1,0), (1,1)):
        mask = (age < -1) | ((age == -1) & bool(early)) | ((age == 0) & bool(late))
        x = visible[mask]
        posterior, logs, means = [], [], []
        for c in cs:
            root = np.linalg.cholesky(c[np.ix_(x, x)])
            kxy = c[np.ix_(x, y)]
            w = cho_solve((root, True), kxy)
            posterior.append(np.diag(c)[y] - (w*kxy).sum(0))
            if law == "M":
                v = solve_triangular(root, full[:,mask].T, lower=True)
                logs.append(-.5 * (v*v).sum(0) - np.log(np.diag(root)).sum())
                means.append(full[:,mask] @ w)
        risk = np.mean(posterior)
        if law == "M":
            p = expit(logs[0] - logs[1])
            risk += np.mean((p*(1-p))[:,None] * (means[0]-means[1])**2)
        risks.append(float(risk))
    j = risks[2] - risks[3] - risks[0] + risks[1]
    return [*risks, j]


def panel():
    import pandas as pd
    rows = []
    for i, template in enumerate(GROUPS["pilot"]):
        name = ("open", "cluster", "line", "narrow")[i%4]
        for gap in world.GAPS:
            for law in LAWS:
                row = grid_probe(law, template, name, gap, 1024)
                rows.append([template,name,gap,law,*row])
    frame = pd.DataFrame(rows, columns="template layout gap law R00 R01 R10 R11 J".split())
    dest = HERE/"pilot"
    dest.mkdir(exist_ok=True)
    frame.to_csv(dest/"conditional.csv",index=False,float_format="%.10g")
    print(frame.groupby(["law","layout"])["J"].agg(["mean","min","max"]))
    print(frame[frame.layout.isin(["open","cluster"])].groupby("law").J.mean())


if __name__ == "__main__":
    panel()
