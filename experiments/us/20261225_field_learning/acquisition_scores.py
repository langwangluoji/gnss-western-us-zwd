"""Fixed-support acquisition metrics. Prior means are shared with conditioning."""

import numpy as np
import pandas as pd

import thinning
import condition_scores as snapshots
from acquisition import BASE, BUDGET, HOME, INDEX, K, LABELS, PLAN, path
from conditioning import MODES, layout
from domain import HERE, STORE, WORK, inputs, digest, read, table, dump
from resampling import DRAWS, Blocks, ratio, stats, time_sum
from law_intervals import crps

DESIGN = HERE / "acquisition_design.csv"
METRICS = ("mse", "gain", "variance_drop", "movement", "product", "crps")
ALL = ("prior", "all")


def endpoints(name, seed):
    t = snapshots.load(name, seed)
    return t[0, :, ..., 0].copy(), t[MODES.index("field"), :, ..., 0].copy()


def inspect(data, rank, name, ix, first, ids, seed):
    from seal import weight_path

    p = path(name, seed)
    rec = read(p.with_suffix(".json"))
    assert rec["file"] == digest(p) and rec["rule"] == digest(PLAN)
    assert rec["weights"] == digest(weight_path("continued", seed))
    assert rec["core"] == digest(WORK / "core/wet_field.py")
    assert rec["reference"] == digest(STORE / "references.npz")
    assert (rec["rank"], rec["layout"], rec["seed"]) == (rank, name, seed)
    for key, expected in rec["source"].items():
        assert digest(HERE / key) == expected
    meta = rec["diagnostics"]
    assert meta["original"] == digest(snapshots.path(name, seed))
    assert meta["sparse"] == digest(
        thinning.HOME / name / "cpu" / f"continued_{seed}.npz"
    )
    assert meta["maximum_all_error_mm"] < 1e-8
    clock = data["ts"][ix] - data["start"]
    valid = np.isfinite(data["z"][clock[:, None], ids])
    m = valid.sum(1)
    assert m.min() == meta["min_available"] and m.max() == meta["max_available"]
    with np.load(p) as packet:
        for k, v in (("ix", ix), ("first", first), ("ids", ids)):
            np.testing.assert_array_equal(packet[k], v)
        order = packet["selected"]
        forecasts = packet["forecast"]
    assert order.shape == (669, len(LABELS), K)
    assert forecasts.shape == (len(LABELS), len(BUDGET), 2, 669, 150)
    assert order.min() >= 0 and order.max() < len(ids)
    assert np.all(valid[np.arange(len(ix))[:, None, None], order])
    assert (np.diff(np.sort(order, axis=-1), axis=-1) > 0).all()
    rng = np.random.default_rng(BASE + rank)
    for v, chosen in zip(valid, order[:, 0]):
        np.testing.assert_array_equal(chosen, rng.permutation(np.flatnonzero(v))[:K])
    assert np.isfinite(forecasts).all() and forecasts[:, :, 1].min() > 0
    assert np.diff(forecasts[:, :, 1], axis=1).max() <= 1e-10
    prior, complete = endpoints(name, seed)
    assert (forecasts[:, 0, 1] <= prior[1] + 1e-10).all()
    assert (forecasts[:, -1, 1] >= complete[1] - 1e-10).all()
    available = (prior[1] ** 2 - complete[1] ** 2).mean()
    rows = []
    for j, k in enumerate(BUDGET):
        full = order[:, -1, :k]
        for i, tag in enumerate(LABELS):
            psel = order[:, i, :k]
            same = (psel[:, :, None] == full[:, None, :]).any(2).sum(1)
            pred = forecasts[i, j]
            gain = (prior[1] ** 2 - pred[1] ** 2).mean()
            assert 0 < gain <= available + 1e-9
            rows.append(
                dict(
                    policy=name.split("_")[0],
                    layout=name,
                    member=seed,
                    selector=tag,
                    budget=k,
                    issues=len(ix),
                    points=prior[0].size,
                    min_available=m.min(),
                    mean_available=m.mean(),
                    max_available=m.max(),
                    overlap=same.mean() / k,
                    all_same=np.mean(same == k),
                    variance_drop=gain,
                    available_drop=available,
                    fraction=gain / available,
                    movement=((pred[0] - prior[0]) ** 2).mean(),
                )
            )
        if k == 1:
            assert (
                rows[-1]["variance_drop"]
                >= max(x["variance_drop"] for x in rows) - 1e-10
            )
    return dict(rec, receipt=digest(p.with_suffix(".json"))), rows


def evidence(inventory=False, create=False):
    if inventory and not INDEX.is_file():
        return dict(pending=[INDEX.name], issued=len(list(HOME.glob("*.json"))))
    if create:
        thinning.open_plan()
    data = inputs()
    checks, measures = [], []
    for rank, args in enumerate(layout(data)):
        for seed in thinning.SEEDS:
            receipt, rows = inspect(data, rank, *args, seed)
            checks.append(receipt)
            measures.extend(rows)
    assert len(checks) == 16
    frame = pd.DataFrame(measures)
    if create:
        table(DESIGN, frame)
    pd.testing.assert_frame_equal(
        pd.read_csv(DESIGN), frame, check_exact=False, rtol=1e-10, atol=1e-9
    )
    meta = dict(
        runs=checks,
        rule=digest(PLAN),
        evidence=digest(DESIGN),
        implementation=digest(HERE / "acquisition_scores.py"),
        selectors=list(LABELS),
        budget=list(BUDGET),
    )
    if create:
        dump(INDEX, meta)
    assert read(INDEX) == meta
    return dict(verification=digest(INDEX), files=len(checks))


class Sample:
    """Station macro and record-pooled weights for the same draws."""

    def __init__(self, raw, y, ix, draws):
        bb = Blocks(raw["ts"][ix], raw["q"], draws=draws, anchor=raw["ts"][0])
        self.block = bb
        self.y = y[ix, :, 0].astype(float)
        ok = np.isfinite(self.y)
        eligible = (np.isfinite(y[:, :, 0]).sum(0) >= 120) & (ok.sum(0) >= 30)
        self.valid = ok & eligible
        b = bb.B @ time_sum(self.valid.astype(float), bb.t)
        self.n = b
        self.w = bb.station * (b > 0)
        self.stations = self.w.sum(1)
        self.den = (b * bb.station).sum(1)
        assert self.stations.min() > 0 and self.den.min() > 0
        self.n_valid = int(self.valid.sum())
        self.n_sites = int(eligible.sum())

    def macro(self, e):
        sq = np.where(self.valid, e, 0.0) ** 2
        total = self.block.B @ time_sum(sq, self.block.t)
        rms = np.sqrt(ratio(total, self.n))
        return (np.nan_to_num(rms) * self.w).sum(1) / self.stations

    def pooled(self, sums):
        values = {}
        for key, record in sums.items():
            x = self.block.B @ record
            values[key] = (x * self.block.station).sum(1) / self.den
        return values

    def add(self, dest, pred, base):
        m, s = pred
        error = self.y - m
        shift = m - base[0]
        counts = [
            error**2,
            (self.y - base[0]) ** 2 - error**2,
            base[1] ** 2 - s**2,
            shift**2,
            error * shift,
            crps(error, s),
        ]
        for key, x in zip(METRICS, counts):
            row = time_sum(np.where(self.valid, x, 0), self.block.t)
            if key in dest:
                dest[key] += row
            else:
                dest[key] = row
        return self.macro(error)


def predictions(name, seed):
    prior, other = endpoints(name, seed)
    with np.load(path(name, seed)) as f:
        issued = f["forecast"]
    yield "prior", prior
    yield "all", other
    for i, key in enumerate(LABELS):
        for j, k in enumerate(BUDGET):
            yield f"{key}_{k}", issued[i, j]


def aggregate(panel, policy, loader):
    macro, sufficient, rows = {}, {}, []
    for i in range(thinning.N):
        name = f"{policy}_48_{i}"
        for seed in thinning.SEEDS:
            sample = dict(loader(name, seed))
            assert set(sample) == set(ALL) | {
                f"{s}_{k}" for s in LABELS for k in BUDGET
            }
            for key, forecast in sample.items():
                record = sufficient.setdefault(key, {})
                a = panel.add(record, forecast, sample["prior"])
                macro.setdefault(key, []).append(a)
                rows.append(
                    dict(
                        layout=name,
                        seed=seed,
                        method=key,
                        rmse=a[0],
                        mse=np.mean(((panel.y - forecast[0])[panel.valid]) ** 2),
                    )
                )
    ans = {}
    for key, group in macro.items():
        assert len(group) == thinning.N * len(thinning.SEEDS)
        values = panel.pooled(sufficient[key])
        value = {label: arr / len(group) for label, arr in values.items()}
        value["rmse"] = np.mean(group, axis=0)
        np.testing.assert_allclose(
            value["movement"] + 2 * value["product"],
            value["gain"],
            rtol=1e-10,
            atol=1e-8,
        )
        ans[key] = value
    for key in ans:
        np.testing.assert_allclose(
            ans["prior"]["mse"] - ans[key]["mse"], ans[key]["gain"], atol=1e-8
        )
    for k in BUDGET:
        for tag in LABELS[:-1]:
            lhs = ans[f"field_{k}"]
            rhs = ans[f"{tag}_{k}"]
            ans[f"field-{tag}_{k}"] = {r: lhs[r] - rhs[r] for r in lhs}
    return ans, rows


def analyse(raw, y, loader=predictions, draws=DRAWS):
    ix = thinning.sample(raw)[0]
    panel = Sample(raw, y, ix, draws)
    values, family, fits = {}, [], []
    for policy in thinning.TYPES:
        group, rows = aggregate(panel, policy, loader)
        fits.extend(rows)
        for k, rec in group.items():
            for metric, arr in rec.items():
                name = policy + ":" + k + ":" + metric
                values[name] = arr
                if metric == "mse" and k.startswith("field-") and k.endswith("_8"):
                    family.append(name)
    assert len(family) == 12
    effects = stats(values, family)
    effects[["allocation", "method", "metric"]] = effects.name.str.split(
        ":", expand=True
    )
    return pd.DataFrame(fits), effects.assign(n=panel.n_valid, sites=panel.n_sites)


def run(raw, y, folder, manifest, draws=DRAWS):
    assert evidence() == manifest["fixed"]["acquisition"]
    fits, effects = analyse(raw, y, draws=draws)
    old = pd.read_csv(folder / "conditioning_scores.csv").query("lead=='now'")
    pooled = pd.read_csv(folder / "conditioning_moments.csv").query("lead==0")
    a = effects.set_index(["allocation", "method", "metric"])
    for policy in thinning.TYPES:
        for key, prev in zip(ALL, ("prior", "field")):
            truth = old.loc[old.name == policy + ":" + prev].iloc[0]
            cols = ["estimate", "lo", "hi"]
            np.testing.assert_allclose(
                a.loc[(policy, key, "rmse"), cols].to_numpy(float),
                truth[cols].to_numpy(float),
                atol=5e-8,
                rtol=0,
            )
            base = pooled[(pooled.policy == policy) & (pooled.method == prev)]
            base = base.set_index("name")
            for metric in METRICS:
                np.testing.assert_allclose(
                    a.loc[(policy, key, metric), cols].to_numpy(float),
                    base.loc[metric, cols].to_numpy(float),
                    atol=5e-8,
                    rtol=0,
                )
    table(folder / "acquisition_fits.csv", fits)
    table(folder / "acquisition_scores.csv", effects)


if __name__ == "__main__":
    print(evidence(create=True))
