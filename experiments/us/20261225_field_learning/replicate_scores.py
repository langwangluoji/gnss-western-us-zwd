"""Crossed training-factor sensitivity and loss ablations at matched sites."""

from itertools import product

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from domain import HERE, STORE, ROOT, WORK, read, table, digest, inputs
from replicate import (
    INITIAL,
    ORDER,
    LOSS,
    LOSS_MODELS,
    LOCK,
    PLAN,
    INDEX,
    group,
    issued,
    uses_archive,
)
from replicate_capacity import active, FILE, COMPLETE
from resampling import (
    Blocks,
    Macro,
    DRAWS,
    ENDPOINTS,
    differences,
    stats,
    ratio,
    time_sum,
    multiplicities,
    units,
)
from law_intervals import pooled

WITHDRAW = ("no_increment", "no_composite", "no_auxiliary", "point_only")
FAMILY = tuple(
    f"{metric}:{name}-111" for metric in ("station", "increment") for name in WITHDRAW
)
END = (0, 6)


def evidence(inventory=False):
    if inventory and not FILE.is_file():
        return dict(pending=[FILE.name, INDEX.name], trained=0)
    panel = active()
    if inventory and not INDEX.is_file():
        return dict(
            pending=[INDEX.name],
            trained=sum(
                (group(*member) / "receipt.json").exists() for member in panel.jobs
            ),
        )
    meta = read(LOCK)
    verified = read(HERE / "replicate_check.json")
    assert verified["lock"] == digest(LOCK) and verified["initial"] == meta["initial"]
    assert tuple(meta["seeds"]) == INITIAL and tuple(meta["order"]) == ORDER
    assert meta["steps"] == 26000 and meta["archive"] == digest(PLAN)
    for k, sha in meta["inputs"].items():
        src = WORK / "core/wet_field.py" if k == "export_sha256" else ROOT / k
        assert digest(src) == sha
    data = inputs()
    frame = pd.read_csv(INDEX, dtype={"model": str})
    keys = list(panel.jobs)
    assert (
        list(zip(frame.model, frame.init, frame.order)) == keys
        and len(keys) == panel.count
    )
    for item, member in zip(frame.to_dict(orient="records"), keys):
        tag, ini, order = member
        path = issued(*member)
        folder = group(*member)
        rec = read(folder / "receipt.json")
        assert item == read(path.with_suffix(".json"))
        assert rec["init"] == ini and rec["sampler"] == order and rec["arm"] == tag
        assert rec["switches"] == list(LOSS.get(tag, (1, 1, 1)))
        assert (
            rec["initial"]
            == meta["initial"][str(ini)]["attention" if tag == "attention" else "graph"]
        )
        assert item["initial"] == rec["initial"] and rec["steps"] == 26000
        assert rec["lock"] == item["lock"] == digest(LOCK)
        assert item["design"] == digest(PLAN) and item["issuance"] == digest(
            HERE / "replicate_issue.py"
        )
        assert item["predict"] == digest(HERE / "predict.py")
        assert item["allocation"] == digest(FILE)
        assert item["input"] == digest(STORE / "references.npz")
        assert item["receipt"] == digest(folder / "receipt.json")
        assert item["weights"] == rec["weights"] == digest(folder / "final.pt")
        assert item["dev"] == rec["dev"] == digest(folder / "errors.npz")
        assert rec["curve"] == digest(folder / "log.jsonl")
        assert item["values"] == digest(path)
        with np.load(path) as d:
            np.testing.assert_array_equal(d["names"], data["names"])
            np.testing.assert_array_equal(d["ts"], data["ts"])
            assert d["p"].shape == (2676, 150, 7) and np.isfinite(d["p"]).all()
    return dict(
        plan=digest(PLAN),
        allocation=digest(FILE),
        index=digest(INDEX),
        lock=digest(LOCK),
        members=len(keys),
        check=digest(HERE / "replicate_check.json"),
    )


def augment(v):
    out = {
        **v,
        **differences(
            v, [("111", name) for name in ("attention", "110", "101", "011")]
        ),
    }
    if "GQH" not in out and {"111", "101", "011", "001"} <= set(v):
        out["GQ_given_H"] = (v["111"] - v["101"]) - (v["011"] - v["001"])
        if "000" in v:
            out["111-000"] = v["111"] - v["000"]
    return out


def objective_differences(v):
    w = v["111"]
    a, b, c = [v[k] for k in ("no_increment", "no_composite", "no_both")]
    out = {f"{key}-111": v[key] - w for key in LOSS_MODELS if key != "111"}
    out["increment_effect"] = (w - a + b - c) / 2
    out["composite_effect"] = (w - b + a - c) / 2
    out["interaction"] = w - a - b + c
    np.testing.assert_allclose(
        out["increment_effect"] + out["composite_effect"], w - c, atol=1e-10
    )
    return {**v, **out}


def split(x):
    """Finite two-way sum-of-squares identity on initialization x schedule."""
    x = np.asarray(x, float)
    assert x.shape in ((2, 2), (3, 2)) and np.isfinite(x).all()
    mean = x.mean()
    a = x.mean(1, keepdims=True) - mean
    b = x.mean(0, keepdims=True) - mean
    residual = x - mean - a - b
    st = np.square(x - mean).sum()
    si = 2 * np.square(a).sum()
    so = x.shape[0] * np.square(b).sum()
    sr = np.square(residual).sum()
    np.testing.assert_allclose(si + so + sr, st, atol=1e-12, rtol=1e-11)
    return dict(
        average=mean,
        low=x.min(),
        high=x.max(),
        negative=int((x < 0).sum()),
        archived=(x[0, 0] + x[1, 1]) / 2,
        ss_total=st,
        ss_init=si,
        ss_order=so,
        ss_residual=sr,
    )


def crossings(bank, panel=COMPLETE):
    per = {
        key: augment({tag: bank[tag, *key] for tag in panel.arch})
        for key in panel.cells
    }
    rows = []
    for (ini, order), d in per.items():
        rows.extend(
            dict(model=tag, init=ini, order=order, **dict(zip(ENDPOINTS, x)))
            for tag, x in d.items()
        )
    terms = []
    for key in per[panel.cells[0]]:
        a = np.array([per[c][key] for c in panel.cells]).reshape(
            len(panel.initial), len(ORDER), len(ENDPOINTS)
        )
        for m, ep in enumerate(ENDPOINTS):
            terms.append(dict(model=key, endpoint=ep, **split(a[:, :, m])))
    return pd.DataFrame(rows), pd.DataFrame(terms)


def development():
    from dev_statistics import dev_data, direct

    panel = active()
    ts, q, y, labels = dev_data()
    dens = np.array([int(round(100 * float(k.split("_")[-1]))) for k in labels])
    data = {}
    for tag, init, order in [
        *((k, *cell) for k, cell in product(panel.arch, panel.cells)),
        *(("111", s, s) for s in ORDER if "111" not in panel.arch),
        *((k, s, s) for k, s in product(LOSS_MODELS[1:], ORDER)),
    ]:
        folder = group(tag, init, order)
        rec = read(folder / "receipt.json")
        assert digest(folder / "errors.npz") == rec["dev"]
        with np.load(folder / "errors.npz") as pkt:
            np.testing.assert_array_equal(pkt["origins"], ts)
            np.testing.assert_array_equal(pkt["layouts"], labels)
            error = pkt["errors"]
            np.testing.assert_array_equal(
                np.isfinite(error), np.broadcast_to(np.isfinite(y), error.shape)
            )
            data[tag, init, order] = direct(error)
    rows, variations, losses = [], [], []
    for d in sorted(set(dens)):
        use = dens == d
        assert use.sum() == 3
        b = {key: x[use].mean(0) for key, x in data.items()}
        if panel.arch:
            fits, summary = crossings(b, panel)
            rows.append(fits.assign(density=d))
            variations.append(summary.assign(density=d))
        for order in ORDER:
            a = objective_differences({t: b[t, order, order] for t in LOSS_MODELS})
            for key, f in a.items():
                losses.append(
                    dict(density=d, model=key, seed=order, **dict(zip(ENDPOINTS, f)))
                )
    if rows:
        table(HERE / "replicate_dev.csv", pd.concat(rows, ignore_index=True))
        table(
            HERE / "replicate_variation.csv", pd.concat(variations, ignore_index=True)
        )
    table(HERE / "replicate_loss.csv", pd.DataFrame(losses))


def prediction(tag, ini, order):
    file = issued(tag, ini, order)
    k = "data" if uses_archive(tag, ini, order) else "values"
    assert read(file.with_suffix(".json"))[k] == digest(file)
    with np.load(file) as d:
        return d["p"].astype(float)


def factorial_scores(ts, q, y, loader, minimum=120, draws=DRAWS, panel=COMPLETE):
    macro = Macro(Blocks(ts, q, draws=draws), np.isfinite(y), minimum)
    raw = {}
    bank = {}
    for tag in panel.arch:
        cells = []
        for init, order in panel.cells:
            est = macro.evaluate(loader(tag, init, order) - y)[:, 0, 0]
            raw[tag, init, order] = est[0]
            cells.append(est)
        bank[tag] = np.mean(cells, axis=0)
    df, ss = crossings(raw, panel)
    avg = augment(bank)
    paired = pd.concat(
        [
            stats({k: x[:, j] for k, x in avg.items()}).assign(endpoint=e)
            for j, e in enumerate(ENDPOINTS)
        ],
        ignore_index=True,
    )
    check = ss.merge(
        paired,
        left_on=["model", "endpoint"],
        right_on=["name", "endpoint"],
        validate="one_to_one",
    )
    assert len(check) == len(ss)
    np.testing.assert_allclose(check.estimate, check.average, atol=1e-10)
    return df, ss, paired


class Increment:
    def __init__(self, ts, q, y, minimum=120, draws=DRAWS):
        self.y = y
        dist = cdist(q[:, :2].astype(float), q[:, :2].astype(float)) * 1000
        self.i, self.j = np.where(np.triu((dist > 0) & (dist <= 150), 1))
        mid = (q[self.i].astype(float) + q[self.j].astype(float)) / 2
        blocks = Blocks(ts, q, draws=draws)
        areas, indices = units(blocks.geo(np.concatenate([q, mid])))
        block_mult = multiplicities(
            len(areas), draws, np.random.default_rng(blocks.seed + 1)
        )
        blocks.station = block_mult[:, indices[: len(q)]]
        self.B = blocks
        self.macro = Macro(blocks, np.isfinite(y), minimum)
        self.part = block_mult
        self.map = np.eye(len(areas))[indices[len(q) :]]
        self.truth = {}
        for h in END:
            a = np.where(self.macro.eligible[:, h], y[..., h], np.nan)
            dy = a[:, self.i] - a[:, self.j]
            ok = np.isfinite(dy)
            self.truth[h] = (dy, ok)

    def evaluate(self, p):
        issues = self.macro.evaluate(p - self.y)[:, 0, 0]
        result = {str(k): dict(station=issues[:, k]) for k in range(7)}
        result["future"] = dict(station=issues[:, -1])
        for k in END:
            dy, ok = self.truth[k]
            dm = p[:, self.i, k] - p[:, self.j, k]
            values = np.stack(
                [
                    ok,
                    np.where(ok, (dm - dy) ** 2, 0),
                    np.where(ok, 0.5 * dm**2, 0),
                    np.where(ok, 0.5 * dy**2, 0),
                ],
                -1,
            )
            totals = np.einsum(
                "tpk,ps->tsk", time_sum(values, self.B.t), self.map, optimize=True
            )
            count, sse, semi, obs = pooled(totals, self.B.B, self.part).T
            inc = np.sqrt(ratio(sse, count))
            np.testing.assert_allclose(inc[0], np.sqrt(np.square((dm - dy)[ok]).mean()))
            np.testing.assert_allclose(
                semi[0] / count[0], 0.5 * np.square(dm[ok]).mean()
            )
            result[str(k)].update(
                increment=inc,
                roughness=ratio(semi, count),
                truth=ratio(obs, count),
                pairs=count,
            )
        return result


def loss_scores(ts, q, y, loader, minimum=120, draws=DRAWS):
    estimator = Increment(ts, q, y, minimum, draws)
    summary = {}
    details = []
    for tag in LOSS_MODELS:
        for seed in ORDER:
            record = estimator.evaluate(loader(tag, seed, seed))
            for ep, results in record.items():
                for key, v in results.items():
                    summary.setdefault((ep, key), {}).setdefault(tag, []).append(v)
                    details.append(
                        dict(model=tag, seed=seed, lead=ep, metric=key, estimate=v[0])
                    )
    row = []
    for ep in [*(str(k) for k in range(7)), "future"]:
        data = {}
        for (h, metric), bank in summary.items():
            if h != ep or metric in ("truth", "pairs"):
                continue
            d = objective_differences(
                {name: np.mean(a, axis=0) for name, a in bank.items()}
            )
            data.update({f"{metric}:{k}": v for k, v in d.items()})
        out = stats(data, simultaneous=FAMILY if ep == "0" else None)
        out[["metric", "term"]] = out.name.str.split(":", n=1, expand=True)
        row.append(out.drop(columns="name").assign(lead=ep))
    return pd.DataFrame(details), pd.concat(row, ignore_index=True)


def run(sample, y, folder, seal, draws=DRAWS):
    assert evidence() == seal["fixed"]["replication"]
    args = sample["ts"], sample["q"], y.astype(float), prediction
    panel = active()
    if panel.arch:
        members, ss, estimates = factorial_scores(*args, draws=draws, panel=panel)
    detail, loss = loss_scores(*args, draws=draws)
    original = pd.read_csv(folder / "mean_seed.csv", dtype={"model": str})
    delta = pd.read_csv(folder / "difference_seed.csv", dtype={"name": str})
    for s in ORDER:
        left = original[(original.seed == s) & (original.region == "all")].set_index(
            "model"
        )
        right = delta[delta.seed == s].set_index("name")
        expected = pd.concat([left[ENDPOINTS], right[ENDPOINTS]])
        if panel.arch:
            actual = members[(members.init == s) & (members.order == s)].set_index(
                "model"
            )[ENDPOINTS]
            if "GQ_given_H" in actual.index:
                expected.loc["GQ_given_H"] = (
                    left.loc["111", ENDPOINTS]
                    - left.loc["011", ENDPOINTS]
                    - left.loc["101", ENDPOINTS]
                    + left.loc["001", ENDPOINTS]
                )
            if "111-000" in actual.index:
                expected.loc["111-000"] = (
                    left.loc["111", ENDPOINTS] - left.loc["000", ENDPOINTS]
                )
            np.testing.assert_allclose(
                actual, expected.loc[actual.index].to_numpy(float), atol=2e-9, rtol=1e-9
            )
        for label in ("111", "marginal"):
            row = detail[
                (detail.model == label)
                & (detail.metric == "station")
                & (detail.seed == s)
            ]
            np.testing.assert_allclose(
                row.estimate,
                left.loc[label, ENDPOINTS].to_numpy(float),
                atol=2e-9,
                rtol=1e-9,
            )
    parts = [("loss_members", detail), ("loss_scores", loss)]
    if panel.arch:
        parts.extend(
            [
                ("replicate_members", members),
                ("replicate_variation", ss),
                ("replicate_scores", estimates),
            ]
        )
    for name, data in parts:
        table(folder / (name + ".csv"), data)


if __name__ == "__main__":
    development()
