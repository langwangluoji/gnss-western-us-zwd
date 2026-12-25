"""Matched sensitivity to artificially negative reflected snapshots."""

import numpy as np
import pandas as pd
from domain import HERE, STORE, read, table, dump, digest, inputs
import thinning as th
import snapshot as sn
import snapshot_scores as ss
from conditioning import layout
from resampling import Blocks, DRAWS, ratio, stats, time_sum

PLAN = HERE / "reflection_support_plan.json"
INFO = HERE / "reflection_support.json"
DIAG = HERE / "reflection_support.csv"
MONTH = HERE / "reflection_month.csv"
LOC = sn.HOME / "common.npz"
HOURS = (0, 6)


def acceptable(measured, expected):
    centre, rev = sn.reports(measured, expected)
    invalid = np.stack([(v < 0) | (v > 700) for v in (centre, rev)])
    return ~invalid.any((0, 2))


def common(raw):
    flags = []
    details = []
    for name, ix, first, nxt in layout(raw):
        z = raw["z"][np.ix_(raw["ts"][ix] - raw["start"], nxt)]
        for seed in th.SEEDS:
            with np.load(sn.path(name, seed)) as packet:
                np.testing.assert_array_equal(packet["ix"], ix)
                np.testing.assert_array_equal(packet["nxt"], nxt)
                flags.append(acceptable(z, packet["b"]))
                for tag, v in zip(("centre", "reverse"), sn.reports(z, packet["b"])):
                    details.append(
                        dict(
                            name=name, seed=seed, scenario=tag, **sn.describe_reports(v)
                        )
                    )
    flags = np.array(flags)
    valid = flags.all(0)
    records = pd.DataFrame(details)
    assert flags.shape == (16, 669) and valid.sum() == 427 and (~flags).sum() == 808
    assert records.outside.sum() == records.below.sum() == 913
    assert records.available.sum() == 2 * 414606
    assert records[records.scenario == "centre"].outside.sum() == 0
    return ix, valid, records


def diagnostics(common_mask):
    stat = []
    for policy in th.TYPES:
        for j in range(th.N):
            name = f"{policy}_48_{j}"
            for seed in th.SEEDS:
                mu, comp, _ = ss.load(name, seed)
                data = {
                    **comp,
                    "current": mu["current"] - mu["prior"],
                    "raw_gap": mu["current"] - mu["field"],
                    "centred_gap": mu["centred"] - mu["field"],
                    "odd_gap": mu["odd"] - mu["field"],
                }
                for subset, mask in [
                    ("all", np.ones_like(common_mask)),
                    ("in_range", common_mask),
                ]:
                    for k in HOURS:
                        moments = {
                            key: np.mean(v[mask, :, k] ** 2) for key, v in data.items()
                        }
                        stat.append(
                            dict(
                                policy=policy,
                                layout=name,
                                seed=seed,
                                subset=subset,
                                h=k,
                                **moments,
                            )
                        )
    df = pd.DataFrame(stat)
    full = df[df.subset == "all"].set_index(["layout", "seed", "h"])
    reference = (
        pd.read_csv(ss.DIAGNOSTICS)
        .rename(columns={"lead": "h"})
        .set_index(["layout", "seed", "h"])
        .loc[full.index]
    )
    for a, b in zip(
        (*sn.PARTS, "current", "raw_gap", "odd_gap", "centred_gap"),
        (
            "ms_offset",
            "ms_curve",
            "ms_odd",
            "sq_to_prior_current",
            "sq_to_field_current",
            "sq_to_field_odd",
            "sq_to_field_centred",
        ),
    ):
        np.testing.assert_allclose(full[a], reference[b], atol=1e-8, rtol=1e-10)
    return df


def make():
    th.open_plan()
    ss.evidence()
    raw = inputs()
    ix, use, d = common(raw)
    times = raw["ts"][ix]
    month = pd.DatetimeIndex(times.astype("datetime64[h]")).month.to_numpy()
    ids = times - raw["start"]
    delta = np.nanmedian(
        np.abs(raw["z"][ids].astype(float) - raw["z"][ids - 6].astype(float)), axis=1
    )
    assert np.isfinite(delta).all()
    rows = []
    for subset, mask in (
        ("all", np.ones_like(use)),
        ("in_range", use),
        ("excluded", ~use),
    ):
        for m in range(13):
            subset_mask = mask & (month == m) if m else mask
            v = delta[subset_mask]
            rows.append(
                dict(
                    subset=subset,
                    month=m,
                    issues=len(v),
                    mean_change=v.mean() if len(v) else None,
                    median_change=np.median(v) if len(v) else None,
                )
            )
    table(MONTH, pd.DataFrame(rows))
    table(DIAG, diagnostics(use))
    digest_data = th.arrays(LOC, ix=ix, valid=use)
    report = d[d.scenario == "reverse"]
    summaries = []
    for name, x in report.groupby(report.name.str.split("_").str[0]):
        summaries.append(
            dict(
                policy=name,
                reports=int(x.available.sum()),
                invalid=int(x.outside.sum()),
                affected=int(x.affected.sum()),
                minimum=x.minimum.min(),
                maximum=x.maximum.max(),
            )
        )
    dump(
        INFO,
        dict(
            implementation=digest(__file__),
            plan=digest(PLAN),
            source=digest(sn.INDEX),
            inputs=digest(STORE / "references.npz"),
            diagnostic=digest(DIAG),
            months=digest(MONTH),
            valid=int(use.sum()),
            counts=summaries,
            mask=digest_data,
        ),
    )


def evidence(inventory=False):
    if inventory and not INFO.is_file():
        return dict(pending=[INFO.name])
    record = read(INFO)
    for source, label in [
        (__file__, "implementation"),
        (PLAN, "plan"),
        (sn.INDEX, "source"),
        (LOC, "mask"),
        (STORE / "references.npz", "inputs"),
        (DIAG, "diagnostic"),
        (MONTH, "months"),
    ]:
        assert digest(source) == record[label]
    ix, valid, _ = common(inputs())
    with np.load(LOC) as facts:
        np.testing.assert_array_equal(facts["ix"], ix)
        np.testing.assert_array_equal(facts["valid"], valid)
    assert valid.sum() == record["valid"]
    return dict(receipt=digest(INFO), issues=record["valid"])


class Matched:
    """Reweight calendar blocks while keeping eligibility common to both subsets."""

    def __init__(self, blocks, y, eligible, include):
        self.b = blocks
        self.y = y
        self.mask = np.isfinite(y) & include[:, None] & eligible[None, :]
        self.count = blocks.B @ time_sum(self.mask, blocks.t)
        self.weights = blocks.station * (self.count > 0)

    def score(self, p):
        value = np.where(self.mask, (self.y - p) ** 2, 0)
        total = self.b.B @ time_sum(value, self.b.t)
        rmse = np.sqrt(total / np.maximum(self.count, 1))
        return ratio((self.weights * rmse).sum(1), self.weights.sum(1))


def analyse(blocks, y, use, original, loader=ss.load, minimum=30):
    full = np.isfinite(y).sum(0) >= minimum
    eligible = (np.isfinite(y[use]).sum(0) >= minimum) & full & original
    metrics = {}
    support = []
    for subset, accept in (("all", np.ones_like(use)), ("in_range", use)):
        for h in HOURS:
            obj = Matched(blocks, y[..., h], eligible[:, h], accept)
            metrics[subset, h] = obj
            support.append(
                dict(
                    subset=subset,
                    h=h,
                    issues=int(accept.sum()),
                    cases=int(obj.mask.sum()),
                    stations=int(eligible[:, h].sum()),
                    original=int((original[:, h] & full[:, h]).sum()),
                )
            )
    output = []
    for policy in th.TYPES:
        members = {(subset, h): {k: [] for k in sn.MEANS} for subset, h in metrics}
        for j in range(th.N):
            for seed in th.SEEDS:
                m, _, _ = loader(f"{policy}_48_{j}", seed)
                for key, obj in metrics.items():
                    for tag, p in m.items():
                        members[key][tag].append(obj.score(p[..., key[1]]))
        for (subset, h), data in members.items():
            values = {k: np.mean(a, axis=0) for k, a in data.items()}
            for pair in ss.FAMILY + ss.EXTRA:
                a, b = pair.split("-")
                values[pair] = values[a] - values[b]
            output.append(stats(values).assign(subset=subset, h=h, policy=policy))
    return pd.DataFrame(support), pd.concat(output, ignore_index=True)


def run(raw, y, folder, seal, draws=DRAWS):
    assert evidence() == seal["fixed"]["reflection"]
    with np.load(LOC) as pkt:
        ix, use = pkt["ix"], pkt["valid"]
    b = Blocks(raw["ts"][ix], raw["q"], draws=draws, anchor=raw["ts"][0])
    support, scores = analyse(b, y[ix].astype(float), use, np.isfinite(y).sum(0) >= 120)
    original = pd.read_csv(folder / "snapshot_scores.csv").set_index(["name", "lead"])
    for row in support[support.subset == "all"].itertuples():
        if row.stations != row.original:
            continue
        panel = scores[(scores.subset == "all") & (scores.h == row.h)]
        for v in panel.itertuples():
            match = original.loc[v.policy + ":" + v.name, "now" if row.h == 0 else "h6"]
            np.testing.assert_allclose(
                [v.estimate, v.lo, v.hi],
                match[["estimate", "lo", "hi"]].values.astype(float),
                atol=1e-8,
                rtol=0,
            )
    table(folder / "reflection_counts.csv", support)
    table(folder / "reflection_scores.csv", scores)


if __name__ == "__main__":
    make()
    print(evidence())
