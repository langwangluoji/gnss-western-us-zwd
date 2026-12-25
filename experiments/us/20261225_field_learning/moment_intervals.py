"""Second moments of point predictions and matched Gaussian draws.

For an exchangeably oriented pair the mixed marginal variance is the mean
second moment of both endpoints minus the squared overall mean. The mixed
correlation is one minus semivariance divided by this variance. This does
not equal the mean of the conditional correlations.
"""

import numpy as np
import pandas as pd

from assess_law import BASE
from catalog import SEEDS, PRED
from domain import table
from forecast_pairs import geometry, LEADS, METHODS, cached
from increments import groups
from innovations import trajectory
from law_intervals import pooled
from point_analysis import eligible_mask
from resampling import Blocks, stats, DRAWS

TIME_METHODS = ("neural", "stationary")
CENTER = (
    "n",
    "gy",
    "gm",
    "ge",
    "cross",
    "my",
    "sy",
    "mm",
    "sm",
    "v",
    "prod",
    "errprod",
    "errz",
)


def sums(y1, y2, p1, p2, s1, s2, correlations):
    """Per pair, reduce valid issue rows without pairwise deletion across models."""
    ok = np.isfinite(y1) & np.isfinite(y2)

    def add(a):
        return np.where(ok, a, 0.0).sum(0, dtype=float)

    dy, dm = y1 - y2, p1 - p2
    e1, e2 = y1 - p1, y2 - p2
    trial = s1 * s2
    shared = [
        ok.sum(0),
        add(dy**2) / 2,
        add(dm**2) / 2,
        add((e1 - e2) ** 2) / 2,
        add(dm * (e1 - e2)),
        add(y1 + y2) / 2,
        add(y1 * y1 + y2 * y2) / 2,
        add(p1 + p2) / 2,
        add(p1 * p1 + p2 * p2) / 2,
        add(s1 * s1 + s2 * s2) / 2,
        add(trial),
        add(e1 * e2),
        add((e1 * e2) / trial),
    ]
    fields = []
    for rho in correlations:
        fields.extend([add(rho), add(rho * trial)])
    return np.stack(shared + fields, -1)


def scenarios(x, models):
    avg = x[:, 1:] / np.where(x[:, :1] > 0, x[:, :1], np.nan)
    base = dict(zip(CENTER[1:], avg.T))
    gy, gm, ge, c = [base[k] for k in ("gy", "gm", "ge", "cross")]
    np.testing.assert_allclose(gy - gm - ge, c, atol=1.0e-9, rtol=1.0e-9)
    vy = base["sy"] - base["my"] ** 2
    vm = base["sm"] - base["mm"] ** 2
    values = dict(
        observed_gamma=gy,
        point_gamma=gm,
        error_gamma=ge,
        projection=c,
        increment_slope=1 + c / (2 * gm),
        point_gap=gm - gy,
        observed_corr=1 - gy / vy,
        point_corr=1 - gm / vm,
        obs_error_product=base["errprod"],
        standardized_product=base["errz"],
        mean_marginal_variance=base["v"],
        independent_gamma=gm + base["v"],
        independent_gap=gm + base["v"] - gy,
        independent_corr=1 - (gm + base["v"]) / (vm + base["v"]),
    )
    for i, name in enumerate(models):
        rho, cov = avg[:, len(CENTER) - 1 + 2 * i : len(CENTER) + 1 + 2 * i].T
        gamma = gm + base["v"] - cov
        values.update(
            {
                f"{name}_conditional": rho,
                f"{name}_cov": cov,
                f"{name}_gamma": gamma,
                f"{name}_corr": 1 - gamma / (vm + base["v"]),
                f"{name}_gap": gamma - gy,
                f"{name}_var_gap": base["v"] - cov - ge,
            }
        )
    return values


class Group:
    def __init__(self, blocks, select, weight, unit, models):
        self.t = blocks
        self.select = select
        self.weight = weight
        self.unit = unit
        self.models = models
        self.values = np.zeros(
            (len(blocks.time), weight.shape[1], len(CENTER) + 2 * len(models))
        )

    def add(self, row, total):
        use = total[self.select]
        for j, x in enumerate(use.T):
            self.values[row, :, j] = np.bincount(
                self.unit, weights=x, minlength=self.values.shape[1]
            )

    def report(self):
        if not self.values[:, :, 0].sum():
            return None
        raw = pooled(self.values, self.t.B, self.weight)
        values = scenarios(raw, self.models)
        return int(raw[0, 0]), len(np.unique(self.unit)), values


def one_fit(blocks, q, y, p, s, corr, time_corr):
    n = len(q)
    a, b, d, gap = geometry(q)
    t = blocks
    cells = {}
    for k in LEADS:
        for name, mask in groups(d, gap):
            if mask.any():
                args = t.pair_weights(q, a[mask], b[mask], "midpoint")
                cells["space", k, name] = Group(t, mask, *args, METHODS)
    for k in range(1, 7):
        cells["issued", k, "station"] = Group(
            t, np.ones(n, dtype=bool), t.A, t.s, TIME_METHODS
        )
    for ti in range(len(t.time)):
        ix = np.flatnonzero(t.t == ti)
        span = slice(ix[0], ix[-1] + 1)
        assert len(ix) == span.stop - span.start
        for pos, h in enumerate(LEADS):

            def endpoints(x):
                z = x[span, :, h]
                return z[:, a], z[:, b]

            rs = [corr[span, pos, j] for j in range(len(METHODS))]
            total = sums(*endpoints(y), *endpoints(p), *endpoints(s), rs)
            for (kind, k, label), cell in cells.items():
                if kind == "space" and k == h:
                    cell.add(ti, total)
        for k in range(1, 7):
            c = time_corr[span, :, k]
            rs = [c, np.full_like(c, BASE["temporal_1"] ** k)]
            args = [x[span, :, h] for x in (y, p, s) for h in (0, k)]
            cells["issued", k, "station"].add(ti, sums(*args, rs))
    for key, cell in cells.items():
        result = cell.report()
        if result is not None:
            yield key, result


def evaluation(sample, y, read_fits, draws=DRAWS):
    blocks = Blocks(sample["ts"], sample["q"], draws=draws)
    records = {}
    for seed, (p, s, corr, time_corr) in read_fits:
        for key, (n, spatial, vals) in one_fit(
            blocks, sample["q"], y, p, s, corr, time_corr
        ):
            if key not in records:
                records[key] = (n, spatial, [])
            assert (n, spatial) == records[key][:2]
            records[key][-1].append(pd.DataFrame(vals))
        print("moment resampling", seed, flush=True)
    results = []
    for (kind, h, name), (n, spatial, rep) in records.items():
        assert len(rep) == len(SEEDS)
        # Extremely sparse synthetic groups can have empty bootstrap replicates.
        frame = sum(rep) / len(rep)
        if len(frame) > 1 and frame.iloc[1:].isna().any(axis=1).mean() > 0.10:
            levels = pd.DataFrame(
                dict(
                    name=frame.columns,
                    estimate=frame.iloc[0].values,
                    valid_draws=frame.iloc[1:].notna().sum().values,
                )
            )
        else:
            levels = stats(frame)
        results.append(
            levels.assign(design=kind, h=h, band=name, records=n, spatial_units=spatial)
        )
    return pd.concat(results, ignore_index=True)


def fits():
    for seed in SEEDS:
        with np.load(PRED / f"continued_{seed}.npz") as f:
            p = f["p"].astype(float)
            s = f["s"].astype(float) * np.asarray(BASE["scale"])
            time = trajectory(f["f"].astype(float), f["r"].astype(float))[
                :, :, 0, :
            ].copy()
        yield seed, (p, s, cached(seed), time)


def run(sample, y, lat, folder):
    masked = np.where(eligible_mask(y)[None], y, np.nan).astype(float)
    result = evaluation(sample, masked, fits())
    table(folder / "moment_ci.csv", result)
    return result
