"""Do predicted reductions in variance track the gains from actual reports?"""

import numpy as np
import pandas as pd

from update_inputs import F, released, SEEDS, write
from domain import STORE, digest, inputs, read
from resampling import Blocks, stats
from thinning import sample
from resampling import ratio

POLICIES = ("random", "spread")
STRATA = ("all", "below05", "05to25", "25plus")
METRICS = ("count", "drop", "gain", "movement", "product", "rerun_adv")
FEATURES = ("count", "expected", "realised")


def load(which, ix, seed, name=None):
    info = read(F / (which + "_issued.json"))
    if name is None:
        (item,) = [r for r in info["files"] if r["seed"] == seed]
        stem = f"continued_{seed}"
    else:
        (item,) = [r for r in info["runs"] if r["seed"] == seed and r["layout"] == name]
        stem = f"{name}_{seed}"
    p = STORE / which / (stem + ".npz")
    assert digest(p) == item["file"]
    with np.load(p) as f:
        np.testing.assert_array_equal(f["ix"], ix)
        issued = f["forecast"]
    assert np.isfinite(issued).all()
    if which == "acquisition":
        return {
            (label, b): issued[j, k]
            for j, label in enumerate(info["selectors"])
            for k, b in enumerate(info["budget"])
        }
    return dict(zip(info["models"], issued))


class Cells:
    """Sum conditionally observed records before resampling paired square-day blocks."""

    def __init__(self, block):
        m = len(block.space)
        self.g = m * block.t[:, None] + block.s[None]
        self.size = len(block.time) * m
        self.weights = (block.B[:, :, None] * block.A[:, None, :]).reshape(
            len(block.B), self.size
        )
        self.total = {}

    def add(self, key, mask, *values):
        cells = self.g[mask]
        mat = np.column_stack(
            [np.bincount(cells, minlength=self.size)]
            + [np.bincount(cells, v[mask], minlength=self.size) for v in values]
        )
        if key in self.total:
            self.total[key] += mat
        else:
            self.total[key] = mat

    def estimate(self, key, cols):
        a = self.weights @ self.total[key]
        n = a[0, 0]
        if not n:
            return {}, 0
        estimates = ratio(a[:, 1:], a[:, 0, None])
        return dict(zip(cols[1:], estimates.T)), int(n)


def updates(cells, y, valid, models, policy, leads):
    rerun = "fresh" if policy == "next" else "current"
    for h in leads:
        p, s = models["prior"][..., h]
        mu, sd = models["field"][..., h]
        fresh = models[rerun][0, ..., h]
        e = y[..., h] - mu
        shift = mu - p
        drop = s * s - sd * sd
        fraction = drop / (s * s)
        assert fraction.min() >= -1e-10 and fraction.max() <= 1
        gain = (y[..., h] - p) ** 2 - e**2
        adv = (y[..., h] - fresh) ** 2 - e**2
        labels = np.digitize(fraction, [0.05, 0.25])
        for j, tag in enumerate(STRATA):
            ok = valid[..., h] if not j else valid[..., h] & (labels == j - 1)
            cells.add((policy, h, tag), ok, drop, gain, shift * shift, e * shift, adv)


def gate(field_sd, cover_sd):
    """Fixed relative forecast stratification, with no label or validity mask."""
    delta = cover_sd**2 - field_sd**2
    expected = delta.mean(1)
    high = expected > np.median(expected)
    return high[:, None], delta


def acquire(cells, y, valid, models, policy):
    for b in (1, 4, 8, 16):
        mu, sd = models["field", b]
        for comp in ("cover", "random"):
            control, s = models[comp, b]
            hi, difference = gate(sd, s)
            gain = (y - control) ** 2 - (y - mu) ** 2
            cells.add((policy, b, comp, "all"), valid, difference, gain)
            if (b, comp) == (8, "cover"):
                for condition, flag in [("high", hi), ("low", ~hi)]:
                    cells.add(
                        (policy, b, comp, condition), valid & flag, difference, gain
                    )


def score_updates(cells):
    rows, archive = [], {}
    for key in cells.total:
        data, n = cells.estimate(key, METRICS)
        policy, lead, stratum = key
        if n:
            archive[key] = data
            np.testing.assert_allclose(
                data["gain"],
                data["movement"] + 2 * data["product"],
                rtol=1e-9,
                atol=1e-8,
                equal_nan=True,
            )
            data["excess"] = data["gain"] - data["drop"]
        enough = n and np.isfinite(data["gain"]).mean() >= 0.90
        if enough:
            result = stats(data)
        else:
            # Preserve empty and poorly supported groups, suppress their bounds.
            result = pd.DataFrame(
                [
                    dict(
                        name=m,
                        estimate=v[0] if n else np.nan,
                        valid_draws=np.isfinite(v[1:]).sum() if n else 0,
                    )
                    for m, v in (
                        data or {c: None for c in (*METRICS[1:], "excess")}
                    ).items()
                ]
            )
        rows.append(
            result.assign(
                policy=policy, lead=lead, stratum=stratum, replicate_records=n
            )
        )
    out = pd.concat(rows, ignore_index=True)
    # Reproduce published pooled moments at all pre-existing endpoints.
    for study, policies, ends in [
        ("conditioning", POLICIES, (0, 6)),
        ("next_hour", ("next",), (0, 5)),
    ]:
        base = pd.read_csv(F / f"evidence/{study}_moments.csv")
        for policy in policies:
            for h in ends:
                old = (
                    base[
                        (base.method == "field")
                        & (base.policy == policy)
                        & (base.lead == h)
                    ]
                    if study == "conditioning"
                    else base[
                        (base.model == "field")
                        & (base.lead == ("now" if h == 0 else "h5"))
                    ]
                )
                for m, name in [("drop", "variance_drop"), ("gain", "gain")]:
                    a = old[old.name == name].iloc[0]
                    b = archive[policy, h, "all"][m]
                    np.testing.assert_allclose(
                        np.r_[b[0], np.quantile(b[1:], [0.025, 0.975])],
                        [a.estimate, a.lo, a.hi],
                        rtol=0,
                        atol=2e-8,
                    )
    write("update_value", out)


def score_choices(cells):
    data, context, family = {}, [], []
    old = pd.read_csv(F / "evidence/acquisition_scores.csv").set_index("name")

    def add(key, metric, value, count):
        policy, b, comp, label = key
        name = f"{policy}:{b}:{comp}:{label}:{metric}"
        data[name] = value
        context.append(
            dict(
                name=name,
                policy=policy,
                budget=b,
                comparator=comp,
                group=label,
                metric=metric,
                replicate_records=count,
            )
        )
        if metric == "realised" and label in ("high", "high-low"):
            family.append(name)

    for key in cells.total:
        estimates, n = cells.estimate(key, FEATURES)
        policy, b, comp, label = key
        for m, v in estimates.items():
            add(key, m, v, n)
        if label == "all":
            a = old.loc[f"{policy}:field-{comp}_{b}:mse"]
            v = -estimates["realised"]
            np.testing.assert_allclose(
                np.r_[v[0], np.quantile(v[1:], [0.025, 0.975])],
                [a.estimate, a.lo, a.hi],
                atol=2e-8,
                rtol=0,
            )
    for p in POLICIES:
        for metric in FEATURES[1:]:
            prefix = p + ":8:cover:"
            delta = data[prefix + "high:" + metric] - data[prefix + "low:" + metric]
            add((p, 8, "cover", "high-low"), metric, delta, None)
    assert len(family) == 4
    result = pd.DataFrame(context).merge(stats(data, family), on="name", validate="1:1")
    write("choice_value", result)
    print(result.loc[result.sim_hi.notna(), ["name", "estimate", "sim_lo", "sim_hi"]])


def run():
    raw = inputs()
    truth = released(raw)
    ix = sample(raw)[0]
    y = truth[ix]
    valid = (
        np.isfinite(y)
        & (np.isfinite(y).sum(0) >= 30)
        & (np.isfinite(truth).sum(0) >= 120)
    )
    block = Blocks(raw["ts"][ix], raw["q"], anchor=raw["ts"][0])
    assert len(ix) == 669 and valid[..., 0].sum() == 66226
    stream = Cells(block)
    choices = Cells(block)
    for seed in SEEDS:
        updates(stream, y, valid, load("next_hour", ix, seed), "next", range(6))
        for policy in POLICIES:
            for j in range(4):
                name = f"{policy}_48_{j}"
                updates(
                    stream,
                    y,
                    valid,
                    load("conditioning", ix, seed, name),
                    policy,
                    (0, 6),
                )
                acquire(
                    choices,
                    y[..., 0],
                    valid[..., 0],
                    load("acquisition", ix, seed, name),
                    policy,
                )
            print(policy, seed, flush=True)
    score_updates(stream)
    score_choices(choices)


if __name__ == "__main__":
    run()
