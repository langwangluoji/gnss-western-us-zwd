"""Learn a multiplier for weather-scale departures and test annual proxy responses."""

import json
from functools import lru_cache

import numpy as np
import pandas as pd

from transfer_setup import HERE, REGIONS, dump, sha
from forward_test import REPORT, PRIMARY, Labels
from learn_data import entry
from adaptive_memory import CLASSES, NEAR, LATE, context, predictions
from memory_estimate import read
from carry import YEARS, GROUPS
from refit import selection, DECISION
from compare import windows
from verification import save_table

NEAR_KEYS = ("D1", "D2-7", "D1-7")
DECIDED = HERE / "time_decision.json"


def build_input(d, near, mem):
    assert not set(d) & {"labels", "target", "y", "truth"}
    x = d["features"]
    climate = windows(d["season"])
    sd = windows(d["scale"])
    assert near.shape == climate[..., :7].shape
    block = context(x, d["origins"], mem["annual"], mem["seasonal"])
    return dict(
        c=climate,
        s=sd,
        d=near.astype(float) - climate[..., :7],
        u=block,
        v=predictions(mem, x),
    )


@lru_cache(maxsize=48)
def earlier(region, yr, fold):
    assert yr in YEARS and region in REGIONS
    choice = selection()
    assert choice["near"] == ["pooled", "location"] and choice["cycle"] == "season"
    with np.load(entry(region, yr, fold) / "design.npz") as u:
        d = dict(u)
    l = Labels(d)
    d.pop("y")
    v = np.load(REPORT / region / f"{yr}_{fold}" / "pooled_location.npy")
    a = build_input(d, l.absolute(v), read(region, yr, fold, d["names"]))
    return a, l


def normalized(mask):
    eligible = mask.sum(0) >= 30
    ok = mask & eligible[None]
    assert eligible.any()
    return ok / (np.maximum(1, ok.sum(0)) * eligible.sum())


def moments(a, l):
    """Station- and calendar-balanced error moments; no individual target intercepts."""
    out = []
    c, s = a["c"], a["s"]
    truth = l.truth
    for j in range(7):
        use = np.isfinite(truth[..., j]) & (l.n >= 180)[None]
        w = normalized(use).reshape(-1)
        d = a["d"][..., j] / s[..., j]
        e = (truth[..., j] - c[..., j]) / s[..., j]
        u = d[..., None] * a["u"][:, :, j, :]
        v = np.concatenate([u, np.nan_to_num(e[..., None])], -1)
        x = v.reshape(len(w), -1)
        out.append(x.T @ (w[:, None] * x))
    block = []
    for j, (lo, hi) in enumerate(GROUPS):
        sl = slice(lo - 1, hi)
        y = truth[..., sl].mean(-1)
        use = np.isfinite(y) & (l.n >= 180)[None]
        w = normalized(use)
        e = (y - c[..., sl].mean(-1, dtype="f8")) / s[..., sl].mean(-1, dtype="f8")
        v = a["v"]["full"][..., j]
        block.append([np.sum(w * v**2), np.sum(w * v * np.nan_to_num(e))])
    return np.stack(out), np.stack(block)


def fit_moments(gram, attenuation):
    d = gram.shape[-1] - 1
    out = {}
    for name, width in CLASSES.items():
        k = d if width is None else width
        A = gram[:, :k, :k].copy()
        B = gram[:, :k, -1].copy()
        Q = np.diag([0.0] + [0.20] * (k - 1))
        A += gram[:, 0, 0, None, None] * Q[None]
        out[name] = np.linalg.solve(A, B[..., None])[..., 0].tolist()
    out["attenuate"] = np.clip(
        attenuation[:, 1] / np.maximum(1.0e-10, attenuation[:, 0]), 0.0, 1.0
    ).tolist()
    return out


def exposure(a, name, coef):
    assert name in NEAR
    if name == "raw":
        return np.ones_like(a["d"])
    if name == "cut3":
        return np.broadcast_to((np.arange(7) < 3).astype(float), a["d"].shape)
    w = np.asarray(coef[name])
    assert w.ndim == 2 and w.shape[0] == 7
    return np.clip((a["u"][..., : w.shape[1]] * w).sum(-1), 0.0, 1.15)


def predict(a, near, late, coef):
    c = a["c"]
    assert late in LATE
    v = c.copy()
    v[..., :7] += exposure(a, near, coef) * a["d"]
    if late != "zero":
        mat = (
            a["v"]["full"] * np.asarray(coef["attenuate"])[None, None]
            if late == "attenuate"
            else a["v"][late]
        )
        for j, (lo, hi) in enumerate(GROUPS):
            sl = slice(lo - 1, hi)
            v[..., sl] += a["s"][..., sl] * mat[..., j, None]
    return np.maximum(0.0, v)


def assess(stage, year, coef, first=None):
    nearonly = first is None
    choices = NEAR if nearonly else LATE
    rows = []
    for r in REGIONS:
        for j in range(4):
            a, l = earlier(r, year, j)
            for kind in choices:
                near, late = (kind, "zero") if nearonly else (first, kind)
                v = predict(a, near, late, coef)
                score = l.score(v)
                idx = score.set_index("endpoint").rmse
                rows.append(
                    dict(
                        check=stage,
                        region=r,
                        year=year,
                        fold=j,
                        kind=kind,
                        **idx.to_dict(),
                    )
                )
    return pd.DataFrame(rows)


def screen(obs, near=True):
    # First take a mean of station RMSE across spatial folds within each year.
    cols = [*NEAR_KEYS, *PRIMARY]
    full = obs.groupby(["check", "region", "year", "kind"])[cols].mean()
    base = "raw" if near else "zero"
    control = full.xs(base, level="kind")
    change = np.log(full / control.reindex(full.index.droplevel("kind")).to_numpy())
    change["risk"] = change[list(NEAR_KEYS if near else PRIMARY)].mean(1)
    table = change.groupby(["check", "region", "kind"]).mean().reset_index()
    means = table.groupby(["check", "kind"])[["risk", "D1-30", "D31-90"]].mean()
    rank = means.groupby("kind").risk.mean().sort_values()
    eligible = []
    for name in rank.index:
        if name == base:
            continue
        risk = means.xs(name, level="kind")
        count = int(
            (table[(table.check == "drop") & (table.kind == name)].risk < 0.0).sum()
        )
        ok = (
            risk.loc["drop", "D1-30"] <= 0.0
            if near
            else bool((risk["D31-90"] < 0.0).all())
        )
        if (risk.risk < 0.0).all() and count >= 2 and ok:
            eligible.append(name)
    take = eligible[0] if eligible else base
    return dict(selected=take, eligible=eligible, rank=rank.to_dict()), table, full


def main():
    annual = {}
    for yr in YEARS:
        a, b = zip(
            *(moments(*earlier(reg, yr, j)) for reg in REGIONS for j in range(4))
        )
        annual[yr] = (np.mean(a, axis=0), np.mean(b, axis=0))
        print("moments", yr, flush=True)

    def fit(years):
        x, y = zip(*(annual[k] for k in years))
        return fit_moments(np.mean(x, 0), np.mean(y, 0))

    folds = {}
    for mode in ("drop", "past"):
        for yr in YEARS:
            include = [k for k in YEARS if (k != yr if mode == "drop" else k < yr)]
            if len(include) >= 2:
                folds[f"{mode}_{yr}"] = dict(years=include, coef=fit(include))
    report = {}
    first = None
    for label in ("near", "late"):
        rows = []
        for key, m in folds.items():
            mode, yr = key.split("_")
            rows.append(assess(mode, int(yr), m["coef"], first))
            print(label, mode, yr, flush=True)
        data = pd.concat(rows, ignore_index=True)
        result, risks, scores = screen(data, near=label == "near")
        save_table(risks, f"time_{label}_risk", HERE)
        save_table(scores.reset_index(), f"time_{label}_validation", HERE)
        report[label] = result
        if label == "near":
            first = result["selected"]
        print(label, result, flush=True)
    dump(
        dict(
            **report,
            coef=fit(YEARS),
            years=list(YEARS),
            folds=folds,
            component=sha(DECISION),
            protocol=sha(HERE / "reliability_plan.json"),
            code=sha(HERE / "time_response.py"),
        ),
        DECIDED,
    )


def decision():
    a = json.loads(DECIDED.read_bytes())
    assert a["component"] == sha(DECISION) and a["years"] == list(YEARS)
    assert a["protocol"] == sha(HERE / "reliability_plan.json") and a["code"] == sha(
        HERE / "time_response.py"
    )
    return a


if __name__ == "__main__":
    main()
