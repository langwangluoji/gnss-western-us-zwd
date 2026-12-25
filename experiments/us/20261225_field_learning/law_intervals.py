"""Paired resampling for field scores. Every replicate gives the two seeds equal weight."""

import numpy as np
import pandas as pd
from scipy.special import ndtr

from assess_law import METHODS, pair_sets
from resampling import stats, ratio, time_sum, differences


def abs_gaussian(mu, sigma):
    """First folded-normal moment with sigma > 0, including nonzero location."""
    z = mu / sigma
    return mu * (2 * ndtr(z) - 1) + np.sqrt(2 / np.pi) * sigma * np.exp(-0.5 * z**2)


def crps(error, sigma):
    return abs_gaussian(error, sigma) - sigma / np.sqrt(np.pi)


def contrasts():
    pairs = {
        "mixture": ("neural", "stationary", "independent", "conditioned"),
        "neural": ("permuted", "independent", "sites", "shrink"),
        "stationary": ("independent",),
        "sites": ("independent",),
        "innovation": (
            "neural",
            "sites",
            "stationary_innovation",
            "common_ar",
            "fixed_geometry",
            "mixture",
            "independent",
            "stationary",
        ),
        "field_ml": (
            "pooled_time",
            "ar_time",
            "pooled_refit",
            "permuted_time",
            "neural",
            "local_ml",
            "support_ml",
            "broad_ml",
            "innovation",
            "stationary_innovation",
            "sites",
            "stationary",
            "independent",
            "mixture",
        ),
        "pooled_refit": ("pooled_time",),
        "stationary_innovation": ("neural", "sites"),
        "support_ml": ("local_ml",),
        "broad_ml": ("local_ml",),
    }
    return [(a, b) for a, base in pairs.items() for b in base]


def intervals(reps, **meta):
    """Pointwise intervals for levels and matched contrasts."""
    delta = differences(reps, contrasts(), include_factorial=False)
    if set(("field_ml", "support_ml", "broad_ml", "local_ml")).issubset(reps):
        delta["support_by_wide"] = (
            reps["field_ml"] - reps["support_ml"] - reps["broad_ml"] + reps["local_ml"]
        )
    frame = stats({**reps, **delta})
    frame["kind"] = np.where(frame.name.isin(reps), "level", "contrast")
    return frame.assign(**meta)


def pooled(values, time, space=None):
    """values is [time block, space group, measure]. Use row-zero weights for estimates."""
    nt, ns, dim = values.shape
    out = np.empty((len(time), dim))
    for start in range(0, len(time), 160):
        v = slice(start, start + 160)
        totals = (time[v] @ values.reshape(nt, ns * dim)).reshape(-1, ns, dim)
        out[v] = (
            totals.sum(1)
            if space is None
            else np.einsum("rs,rsm->rm", space[v], totals, optimize=True)
        )
    return out


class PairedScores:
    metrics = ("nll", "vs2", "vs1", "diff_crps", "coverage90")

    def __init__(self, blocks, q, seeds, methods=METHODS):
        self.b = blocks
        self.seeds = tuple(seeds)
        self.methods = tuple(methods)
        self.index = {k: i for i, k in enumerate(self.methods)}
        self.meta = {}
        self.cells = {}
        for name, (i, h, j, k) in pair_sets(q).items():
            if name == "time":
                grids = {"station": (blocks.A, blocks.s)}
            else:
                grids = {
                    mode: blocks.pair_weights(q, i, j, mode)
                    for mode in ("midpoint", "endpoints")
                }
            self.meta[name] = grids
            for mode, (boot, group) in grids.items():
                n_meters = 1 if mode == "endpoints" else len(self.metrics)
                self.cells[name, mode] = np.zeros(
                    (len(blocks.time), boot.shape[1], 1 + n_meters * len(self.methods))
                )

    def __call__(self, row, seed):
        assert seed in self.seeds
        block = self.b.t[row]
        count = {}

        def add(name, method, valid, sc, dy, dm):
            if method not in self.index:
                return
            if name not in count:
                count[name] = {
                    mode: ix[valid] for mode, (_, ix) in self.meta[name].items()
                }
            # Add first-order scores without altering the development fitting criterion.
            sd = np.sqrt(sc["variance"])
            sc.update(
                vs1=(np.abs(dy) - abs_gaussian(dm, sd)) ** 2,
                diff_crps=crps(dm - dy, sd),
            )
            for mode, grid in count[name].items():
                cell = self.cells[name, mode][block]
                if self.index[method] == 0:
                    cell[:, 0] += np.bincount(grid, minlength=len(cell))
                for l, key in enumerate(
                    self.metrics[:1] if mode == "endpoints" else self.metrics
                ):
                    pos = 1 + len(self.methods) * l + self.index[method]
                    cell[:, pos] += np.bincount(
                        grid, weights=sc[key], minlength=len(cell)
                    )

        return add

    def compute(self, summary):
        result = []
        for (group, mode), cell in self.cells.items():
            if cell[:, :, 0].sum() == 0:
                raise ValueError("Empty pair population")
            source = (
                summary[summary.group == group]
                .set_index("model")
                .loc[list(self.methods)]
            )
            expected = float(cell[:, :, 0].sum() / len(self.seeds))
            np.testing.assert_allclose(source.pairs_per_fit, expected)
            for weighting in ([mode, "time"] if mode != "endpoints" else [mode]):
                space = self.meta[group][mode][0] if weighting != "time" else None
                vals = pooled(cell, self.b.B, space)
                means = ratio(vals[:, 1:], vals[:, :1]).reshape(
                    len(vals), -1, len(self.methods)
                )
                for j in range(means.shape[1]):
                    key = self.metrics[j]
                    np.testing.assert_allclose(
                        means[0, j], source[key].values, atol=1e-10, rtol=1e-9
                    )
                    result.append(
                        intervals(
                            dict(zip(self.methods, means[:, j].T)),
                            group=group,
                            metric=key,
                            sampling=weighting,
                            pairs_per_fit=int(expected),
                        )
                    )
        return pd.concat(result, ignore_index=True)


FIELD_METRICS = (
    "nll",
    "quadratic",
    "log_scale",
    "mean_var0",
    "mean_var6",
    "mean_nll0",
    "mean_nll6",
    "mean_cover0",
    "mean_cover6",
    "mean_crps0",
    "mean_crps6",
)


def field_intervals(frame, blocks, seeds):
    rows = []
    for group, part in frame.groupby("group"):
        if part.groupby(["idx", "seed", "model"]).size().max() != 1:
            raise ValueError("Repeated issue")
        part = part.sort_values(["idx", "seed", "model"])
        idx = part.idx.unique()
        methods = sorted(part.model.unique())
        expected = pd.MultiIndex.from_product(
            [idx, sorted(seeds), methods], names=["idx", "seed", "model"]
        )
        if not expected.equals(part.set_index(["idx", "seed", "model"]).index):
            raise ValueError("Unmatched joint score records.")
        x = part[list(FIELD_METRICS)].values.reshape(
            len(idx), len(seeds), len(methods), -1
        )
        x = x.mean(1)
        values = np.zeros((len(blocks.t), len(methods) * len(FIELD_METRICS)))
        values[idx] = x.reshape(len(idx), -1)
        counts = np.zeros((len(blocks.t), 1))
        counts[idx] = 1
        reps = blocks.series(values, counts).reshape(len(blocks.B), len(methods), -1)
        for i, name in enumerate(FIELD_METRICS):
            rows.append(
                intervals(
                    dict(zip(methods, reps[:, :, i].T)),
                    group=group,
                    metric=name,
                    sampling="time",
                    issues=len(idx),
                )
            )
    return pd.concat(rows, ignore_index=True)


def marginal_parts(y, p, s):
    assert np.all(s > 0)
    e = p - y
    z = e / s
    out = dict(
        nll=0.5 * (np.log(2 * np.pi) + z * z) + np.log(s),
        crps=crps(e, s),
        sigma=s,
        standardized=z,
        z2=z**2,
        pit=ndtr(-z),
        below_zero=ndtr(-p / s),
        left90=(z > 1.6448536269514722).astype(float),
        right90=(z < -1.6448536269514722).astype(float),
    )
    for pct, q in [
        (50, 0.6744897501960817),
        (80, 1.2815515655446004),
        (90, 1.6448536269514722),
        (95, 1.959963984540054),
    ]:
        out["coverage" + str(pct)] = (np.abs(z) <= q).astype(float)
        out["width" + str(pct)] = 2 * q * s
    return out


def marginal_intervals(blocks, y, files, scale):
    """Pooled valid site-hours. The mask precedes both predictions and scores."""
    out = []
    pit = []
    for k in range(7):
        keep = np.isfinite(y[:, :, k])
        cnt = time_sum(keep, blocks.t)
        collection = []
        for seed, (mu, sd) in files.items():
            for calibration, multiplier in (("original", 1.0), ("scaled", scale[k])):
                scores = marginal_parts(
                    y[:, :, k], mu[:, :, k], sd[:, :, k] * multiplier
                )
                totals = np.stack(
                    [
                        time_sum(np.where(keep, array, 0), blocks.t)
                        for array in scores.values()
                    ],
                    axis=-1,
                )
                hist = np.histogram(scores["pit"][keep], bins=np.linspace(0, 1, 11))[0]
                assert hist.sum() == int(keep.sum())
                for bucket, num in enumerate(hist):
                    pit.append(
                        dict(
                            lead=k,
                            seed=seed,
                            calibration=calibration,
                            decile=bucket + 1,
                            count=int(num),
                            total=int(keep.sum()),
                        )
                    )
                collection.append(totals)
        labels = list(scores)
        array = (
            np.stack(collection, axis=-2)
            .reshape(*cnt.shape, len(files), 2, len(labels))
            .mean(2)
        )
        flat = np.concatenate((cnt[..., None], array.reshape(*cnt.shape, -1)), axis=2)
        for sampling, weight in (("two_way", blocks.station), ("time", None)):
            vals = pooled(flat, blocks.B, weight)
            levels = ratio(vals[:, 1:], vals[:, :1]).reshape(len(vals), 2, len(labels))
            for i, name in enumerate(labels):
                orig, scaled = levels[:, :, i].T
                out.append(
                    stats(
                        {
                            "original": orig,
                            "scaled": scaled,
                            "scaled-original": scaled - orig,
                        }
                    ).assign(
                        metric=name, lead=k, sampling=sampling, records=int(keep.sum())
                    )
                )
    return pd.concat(out, ignore_index=True), pd.DataFrame(pit)
