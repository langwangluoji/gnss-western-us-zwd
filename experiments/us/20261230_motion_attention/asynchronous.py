"""Exact comparison of staggered and grouped synthetic histories. CPU only."""

from dataclasses import replace
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve, helmert
from scipy.special import expit
from world import (
    HERE,
    VELOCITY,
    blocks,
    conditional,
    draw,
    layout,
    reports,
    sha,
    write_json,
)

DEST = HERE / "asynchronous"
DESIGN = ["layout", "reports", "pattern"]
METRICS = [
    "raw_accuracy",
    "raw_evidence",
    "raw_gain",
    "demeaned_accuracy",
    "demeaned_evidence",
    "demeaned_gain",
    "demeaned_cost",
    "evidence_rms",
]


def schedules(template, n):
    """A Latin square gives at most one shared slot between distinct sites."""
    order = np.random.default_rng([304522, template]).permutation(16)
    a, b = order // 4, order % 4
    c = (a + b) % 4
    final = np.arange(-3, 1)
    if n == 3:
        times = [np.array([-12, -11, -10, -6]), np.array([-9, -8, -7, -5]), final]
        indices = [a, b, c]
    elif n == 2:
        times = [np.arange(-9, -5), final]
        indices = [a, c]
    else:
        raise ValueError(n)
    result = {}
    for key, index in (("grouped", [c] * n), ("staggered", indices)):
        slots = np.stack([v[i] for v, i in zip(times, index, strict=True)], axis=1)
        # Early and middle are names of disjoint sets. In the staggered
        # schedule -6 may follow -9. Both sets precede every final report.
        assert (slots[:, :-1] < slots[:, -1:]).all()
        mask = np.zeros((16, 13), bool)
        mask[np.arange(16)[:, None], slots + 12] = True
        assert (mask.sum(1) == n).all() and set(mask.sum(0)) == {0, 4}
        result[key] = mask
    x, y = result.values()
    np.testing.assert_array_equal(x.sum(0), y.sum(0))
    np.testing.assert_array_equal(x[:, ::-1].argmax(1), y[:, ::-1].argmax(1))
    return result


def rectangles(mask):
    # Count time pairs shared by two sites, and the three supported lags.
    i, j = np.triu_indices(len(mask), 1)
    common = mask[i] & mask[j]
    n = common.sum(1)
    return dict(
        all_rectangles=int((n * (n - 1) // 2).sum()),
        **{
            f"d{lag}": int((common[:, lag:] & common[:, :-lag]).sum())
            for lag in (1, 3, 6)
        },
    )


def precision(c):
    factor = cho_factor(c)
    return cho_solve(factor, np.eye(len(c))), 2 * np.log(factor[0].diagonal()).sum()


def posterior(parts, y, T):
    z = y @ T.T
    cov = [T @ c @ T.T for c, b in parts]
    cross = [b @ T.T for c, b in parts]
    (qp, lp), (qn, ln) = map(precision, cov)
    H = qn - qp
    kp, kn = cross[0] @ qp, cross[1] @ qn
    ell = 0.5 * (ln - lp + ((z @ H) * z).sum(1))
    plus = expit(ell)
    mean = z @ kn.T + plus[:, None] * (z @ (kp - kn).T)
    linear = z @ np.linalg.solve(cov[0] + cov[1], (cross[0] + cross[1]).T)
    # Independent density evaluations after whitening with the mean covariance.
    root = np.linalg.cholesky(0.5 * (cov[0] + cov[1]))
    whiten = np.linalg.inv(root)
    a = whiten @ (0.5 * (cov[0] - cov[1])) @ whiten.T
    vals, vec = np.linalg.eigh(a)
    u = z @ whiten.T @ vec
    alternative = (u * u) @ (vals / (1 - vals**2)) - np.arctanh(vals).sum()
    np.testing.assert_allclose(ell, alternative, atol=5e-10, rtol=1e-10)
    metrics = dict(
        accuracy=np.maximum(plus, 1 - plus).mean(),
        evidence=np.mean((2 * plus - 1) ** 2),
        gain=np.mean((mean - linear) ** 2),
    )
    return mean, metrics, (H, kp, kn)


def local_ranks(maps, n):
    H, kp, kn = maps
    rest = np.arange(len(H))
    rows = []
    for i in range(16):
        station = rest // n == i
        # The stated rank of a matrix uses one relative scale per block.
        items = dict(
            cross=H[~station][:, station],
            precision=H[:, station],
            joint=np.vstack([H, kp, kn])[:, station],
        )
        values = {
            "station": i,
            "remaining_curvature": np.linalg.norm(H[~station][:, ~station]),
            "remaining_prediction": np.linalg.norm((kp - kn)[:, ~station]),
        }
        for name, x in items.items():
            sv = np.linalg.svd(x, compute_uv=False)
            ratio = sv / sv[0] if sv[0] else np.zeros_like(sv)
            values[name + "_ratio"] = ratio[-1]
            for e in (8, 12):
                values[f"{name}_{e}"] = int((ratio > 10.0 ** (-e)).sum())
        rows.append(values)
    return pd.DataFrame(rows)


def assess(grid, batch, n, velocity=VELOCITY):
    from motion import evidence
    import torch

    z = reports(grid, batch.obs)
    parts = [(c, b[::7]) for c, b, _ in (blocks(grid, s * velocity) for s in (1, -1))]
    raw, r, maps = posterior(parts, z, np.eye(16 * n))
    check = conditional(grid, batch.obs, velocity)
    np.testing.assert_allclose(check[3][..., 0], raw, atol=1.0e-9)
    # Orthonormal contrasts span exactly the per-site demeaned histories.
    proj = np.kron(np.eye(16), helmert(n))
    reduced, d, _ = posterior(parts, z, proj)
    raw_tensor = torch.from_numpy(batch.obs.astype(float))
    coords = torch.tensor(grid.xy).expand(len(z), -1, -1)
    score = evidence(raw_tensor, coords)[:, 0].numpy()
    counts = rectangles(grid.mask)
    if n == 2 or not counts["all_rectangles"]:
        np.testing.assert_allclose(score, 0, atol=1e-12)
    row = {
        **counts,
        **{"raw_" + k: v for k, v in r.items()},
        **{"demeaned_" + k: v for k, v in d.items()},
        "demeaned_cost": np.mean((raw - reduced) ** 2),
        "evidence_rms": np.sqrt(np.mean(score**2)),
    }
    return row, local_ranks(maps, n)


def summary(data):
    draws = np.random.default_rng(773691).integers(24, size=(4096, 24))
    rows = []
    for (g, n), u in data.groupby(DESIGN[:2]):
        samples = {}
        for key, w in u.groupby("pattern"):
            w = w.set_index("template").sort_index()
            assert list(w.index) == list(range(700, 724))
            samples[key] = w[METRICS].to_numpy()
        samples["staggered_minus_grouped"] = samples["staggered"] - samples["grouped"]
        for key, v in samples.items():
            lo, hi = np.quantile(v[draws].mean(1), [0.025, 0.975], axis=0)
            for col, m, lower, upper in zip(METRICS, v.mean(0), lo, hi, strict=True):
                rows.append(
                    dict(
                        layout=g,
                        reports=n,
                        pattern=key,
                        metric=col,
                        estimate=m,
                        lo=lower,
                        hi=upper,
                    )
                )
    return pd.DataFrame(rows)


def main():
    import torch

    torch.set_num_threads(1)
    units = []
    ranks = []
    for template in range(700, 724):
        for geo in ("open", "cluster", "line"):
            original = layout(template, geo, "block")
            for n in (2, 3):
                for key, mask in schedules(template, n).items():
                    tags = dict(layout=geo, template=template, reports=n, pattern=key)
                    grid = replace(original, mask=mask)
                    batch = draw(grid, [105777, template], 256)
                    if key == "grouped":
                        base, initial = batch, mask
                    else:
                        ids = initial & mask
                        np.testing.assert_array_equal(
                            batch.obs[:, ids], base.obs[:, ids]
                        )
                        for field in ("target", "sign", "issue"):
                            np.testing.assert_array_equal(
                                getattr(batch, field), getattr(base, field)
                            )
                    values, sv = assess(grid, batch, n)
                    if geo == "line":
                        assert (
                            values["raw_evidence"] < 1e-20
                            and values["raw_gain"] < 1e-18
                        )
                        assert (sv.precision_8 == 0).all()
                    units.append(tags | values)
                    ranks.append(sv.assign(**tags))
    data = pd.DataFrame(units)
    rank = pd.concat(ranks, ignore_index=True)
    assert len(data) == 288 and len(rank) == 4608
    results = []
    for key, group in rank.groupby(DESIGN):
        n = key[1]
        result = dict(zip(DESIGN, key, strict=True))
        result["blocks"] = len(group)
        for prop in ("remaining_curvature", "remaining_prediction"):
            result[prop + "_min"] = group[prop].min()
        for label in ("precision", "cross", "joint"):
            result[label + "_min_ratio"] = group[label + "_ratio"].min()
            for e in (8, 12):
                x = group[f"{label}_{e}"]
                result[f"{label}_{e}_full"] = int((x == n).sum())
                result[f"{label}_{e}_min"] = x.min()
        results.append(result)
    tab = pd.DataFrame(results)
    DEST.mkdir(exist_ok=True)
    tables = {}
    for file, df in (
        ("units.csv", data),
        ("summary.csv", summary(data)),
        ("ranks.csv", tab),
    ):
        df.to_csv(DEST / file, index=False, float_format="%.15g", lineterminator="\n")
        tables[file] = sha(DEST / file)
    write_json(
        DEST / "manifest.json",
        dict(
            sources={
                p: sha(HERE / p)
                for p in (
                    "asynchronous_design.json",
                    "asynchronous.py",
                    "motion.py",
                    "world.py",
                )
            },
            tables=tables,
            detail="Known-law simulation only, 24 held templates, 256 histories per geometry. Gain is relative to the best linear rule on the same inputs. The demeaned cost uses the full posterior as reference. Empirical ranks use blockwise relative thresholds.",
        ),
    )
    print(data.groupby(DESIGN)[METRICS].mean().round(5).to_string())
    print(
        tab[
            DESIGN
            + ["cross_min_ratio", "cross_8_full", "cross_12_full", "joint_8_full"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
