"""Compare eight sparse marginal laws under the pre-issued mask and paired draws."""

import numpy as np
import pandas as pd
from domain import table
from resampling import Blocks, DRAWS, stats, ratio
from distill_issue import METHODS, ADAPTED, dr, load, predict_only, evidence
from margin_scores import metrics

METRICS = ("nll", "crps", "coverage90", "width90", "bias", "rmse", "negative", "mae")
MAIN = "soft-original"
OTHERS = tuple("soft-" + k for k in METHODS if k not in ("soft", "original"))
CONTRASTS = (
    MAIN,
    *OTHERS,
    "supervised-original",
    "soft_matched-supervised",
    "teacher_mean-original",
)


class Support:
    """Block sums allow the nonlinear RMSE to be formed before averaging members."""

    def __init__(self, blocks, obs, eligibility):
        self.valid = np.isfinite(obs) & eligibility[None]
        self.ix = blocks.t[:, None] * len(blocks.space) + blocks.s[None]
        self.size = len(blocks.space) * len(blocks.time)
        self.weights = (blocks.B[:, :, None] * blocks.A[:, None, :]).reshape(
            len(blocks.B), -1
        )
        self.count = self.weights @ self.aggregate(self.valid)
        if np.any(self.count[0] <= 0):
            raise ValueError("Empty calibration evaluation")

    def aggregate(self, x):
        return np.column_stack(
            [
                np.bincount(self.ix.ravel(), weights=v.ravel(), minlength=self.size)
                for v in np.moveaxis(x, 2, 0)
            ]
        )

    def sums(self, y, m, s):
        v = metrics(y, m, s)
        v["rmse"] = v.pop("squared")
        return {k: self.aggregate(np.where(self.valid, v[k], 0.0)) for k in METRICS}

    def combine(self, bag):
        # Linear scores commute with averaging. For RMSE average the roots.
        out = {}
        for name, values in bag.items():
            matrix = np.hstack(
                [
                    np.mean([x[k] for x in values], axis=0)
                    for k in METRICS
                    if k != "rmse"
                ]
            )
            nll = self.weights @ matrix
            for k, a in zip(
                [k for k in METRICS if k != "rmse"], np.hsplit(nll, len(METRICS) - 1)
            ):
                out[k, name] = ratio(a, self.count)
            ms = self.weights @ np.hstack([x["rmse"] for x in values])
            out["rmse", name] = np.mean(
                [np.sqrt(ratio(ss, self.count)) for ss in np.hsplit(ms, len(values))], 0
            )
        return out


def issued(name, seed):
    base, f = load(name, seed)
    yield "original", predict_only(base)
    with np.load(f) as packet:
        for key in ADAPTED:
            a = packet[key]
            yield key, (a[..., 0], a[..., 1])


def panel(policy, size, ref, y, loader=issued):
    bank = {k: [] for k in METHODS}
    for j in range(dr.thin.N):
        for seed in dr.SEEDS:
            layout = f"{policy}_{size}_{j}"
            for key, (m, s) in loader(layout, seed):
                scores = ref.sums(y, m, s)
                bank[key].append(scores)
    assert all(len(v) == 2 * dr.thin.N for v in bank.values())
    return ref.combine(bank)


def report(values, n):
    rows = []
    for k in METRICS:
        for h in range(7):
            data = {}
            family = []
            for (p, b), a in values.items():
                items = {m: a[k, m][:, h] for m in METHODS}
                for name in CONTRASTS:
                    low, high = name.split("-")
                    items[name] = items[low] - items[high]
                data.update({f"{p}:{b}:{name}": v for name, v in items.items()})
                if k == "nll" and h == 0:
                    family.append(f"{p}:{b}:{MAIN}")
            if family:
                assert len(family) == 4
            tab = stats(data, simultaneous=family)
            tab[["policy", "size", "method"]] = tab.name.str.split(":", expand=True)
            rows.append(tab.drop(columns="name").assign(metric=k, lead=h, n=int(n[h])))
    return pd.concat(rows, ignore_index=True)


def run(data, y, folder, manifest, draws=DRAWS):
    if manifest is not None:
        assert evidence() == manifest["fixed"]["distill"]
    ix = dr.thin.sample(data)[0]
    obs = y[ix].astype(float)
    allow = (np.isfinite(y).sum(0) >= 120) & (np.isfinite(obs).sum(0) >= 30)
    b = Blocks(data["ts"][ix], data["q"], draws=draws, anchor=data["ts"][0])
    ref = Support(b, obs, allow)
    values = {}
    for p in dr.thin.TYPES:
        for size in dr.thin.SIZES:
            values[p, size] = panel(p, size, ref, obs)
            print("Sparse calibration", p, size, flush=True)
    result = report(values, ref.count[0])
    thin = pd.read_csv(folder / "thinning_intervals.csv")
    for k in ["coverage90", "width90", "rmse"]:
        src = {"coverage90": "coverage", "width90": "width"}.get(k, k)
        for (p, size), block in values.items():
            original = (
                thin[thin.layout.str.startswith(f"{p}_{size}_")]
                .groupby("lead")[src]
                .mean()
            )
            np.testing.assert_allclose(
                block[k, "original"][0], original.to_numpy(), rtol=1e-9, atol=1e-10
            )
    table(folder / "distillation.csv", result)
