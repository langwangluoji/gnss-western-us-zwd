"""Risk and coefficients using calibration folds only. No target-series import."""

from dataclasses import dataclass
from functools import lru_cache
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from archive_design import DOMAINS, HERE, RAW, sha, dump
from calendar_inputs import hours_end
from annual_surface import CALENDARS
from calibration_folds import HISTORY, path, checked
from reference_update import BLOCKS, LAMBDA, PERIODS

FIT = RAW / "parameters.json"
SUMMARY = HERE / "decision.json"


@dataclass
class Window:
    keep: np.ndarray
    w: np.ndarray
    y: np.ndarray
    table: np.ndarray
    sd: np.ndarray
    x: dict

    def errors(self, p):
        e = np.where(self.keep, p - self.y, 0.0)
        n = self.keep.sum(0)
        a = np.sqrt((e**2).sum(0) / np.maximum(n, 1))
        return float(np.mean(a[n > 0]))


def roll(y, known, first, last):
    """Columnwise cumulative sums. Always restrict dates to the observed support."""
    assert len(y) == len(known) and y.shape[:2] == known.shape
    b = known[..., None] if y.ndim == 3 else known
    sums = np.cumsum(np.where(b, y, 0.0), axis=0, dtype="f8")
    n = len(y) - 90
    return sums[last : last + n] - sums[first - 1 : first - 1 + n]


def window(data, lo, hi):
    z = data["labels"]
    observed = np.isfinite(z)
    count = roll(observed, observed, lo, hi)
    keep = count >= (hi - lo + 1) * 0.8
    keep &= ((observed.sum(0) >= 180) & (keep.sum(0) >= 30))[None]
    n = (keep.sum(0) > 0).sum()
    assert n > 0
    w = keep.astype(float) / np.maximum(1, keep.sum(0)) / n
    assert abs(w.sum() - 1.0) < 1.0e-8
    truth = roll(z, observed, lo, hi) / np.maximum(1, count)
    predictors = roll(data["table"], observed, lo, hi) / np.maximum(1, count)[..., None]
    scale = roll(data["sd"], observed, lo, hi) / np.maximum(1, count)
    return Window(
        keep, w, truth, predictors, np.maximum(scale, 1.0), {k: data[k] for k in BLOCKS}
    )


@lru_cache(maxsize=20)
def panel(reg, y):
    expected = json.loads((HERE / "development_arrays.json").read_bytes())
    assert reg in DOMAINS and y in HISTORY
    p = path(reg, y)
    assert checked(reg, y)["sha256"] == expected[p.name]
    with np.load(p) as d:
        data = dict(d)
    assert data["labels"].shape == (len(hours_end(y)) + 90, 80)
    return {k: window(data, *k) for k in PERIODS}


def simplex(cov):
    """Minimum regularized mean square deviation from the matched pseudo-query mean."""
    n = len(cov)
    cov = cov + np.eye(n)
    out = minimize(
        lambda a: float(a @ cov @ a),
        np.full(n, 1.0 / n),
        jac=lambda a: 2.0 * (cov @ a),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=[
            dict(
                type="eq", fun=lambda a: float(a.sum() - 1.0), jac=lambda a: np.ones(n)
            )
        ],
        options=dict(ftol=1.0e-10, maxiter=500),
    )
    assert out.success, out.message
    w = np.maximum(out.x, 0.0)
    w = w / w.sum()
    # KKT: the gradient at an inactive column cannot be smaller than the multiplier.
    g = cov @ w
    assert np.min(g) - float(w @ g) > -2.0e-4
    return w


def calendar_fit(frames):
    cov = []
    for v in frames:
        m = v[PERIODS[-1]]
        u = m.table - m.y[..., None]
        ww = (u * np.sqrt(m.w[..., None])).reshape(-1, u.shape[-1])
        cov.append(ww.T @ ww)
    return simplex(np.mean(cov, 0))


def design(frames, w):
    result = {name: [] for name in BLOCKS}
    for key in PERIODS:
        a = {k: [] for k in BLOCKS}
        b = {k: [] for k in BLOCKS}
        for v in frames:
            m = v[key]
            target = (m.y - m.table @ w) / m.sd
            for name, x in m.x.items():
                d = x.reshape(-1, x.shape[-1])
                dw = (x * m.w[..., None]).reshape(d.shape)
                a[name].append(dw.T @ d)
                b[name].append(dw.T @ target.ravel())
        for name in BLOCKS:
            result[name].append((np.mean(a[name], 0), np.mean(b[name], 0)))
    return result


def slopes(moment, penalty):
    return {
        key: [
            np.linalg.solve(xx + np.eye(len(xx)) * penalty, xy).tolist()
            for xx, xy in records
        ]
        for key, records in moment.items()
    }


def create(years):
    assert years and set(years).issubset(HISTORY)
    frames = [panel(r, y) for y in years for r in DOMAINS]
    w = calendar_fit(frames)
    return w, design(frames, w)


def forward():
    rows = []
    for y in HISTORY[1:]:
        w, moment = create([j for j in HISTORY if j < y])
        for reg in DOMAINS:
            for index, key in enumerate(PERIODS):
                m = panel(reg, y)[key]
                c = m.table @ w
                ref = m.errors(c)

                def save(model, p, penalty=None):
                    score = m.errors(p)
                    rows.append(
                        dict(
                            region=reg,
                            year=y,
                            lo=key[0],
                            hi=key[1],
                            sites=int(m.keep.any(0).sum()),
                            cases=int(m.keep.sum()),
                            model=model,
                            penalty=penalty,
                            rmse=score,
                            calendar=ref,
                            gain=ref - score,
                            log_ratio=np.log(score / ref),
                        )
                    )

                for j, name in enumerate(CALENDARS):
                    save(name, m.table[..., j])
                save("calendar", c)
                for penalty in LAMBDA:
                    for tag, b in slopes(moment, penalty).items():
                        save(
                            tag,
                            np.maximum(0.0, c + m.sd * (m.x[tag] @ b[index])),
                            penalty,
                        )
    d = pd.DataFrame(rows)
    assert np.isfinite(d.rmse).all()
    d.to_csv(
        HERE / "forward_validation.csv",
        index=False,
        lineterminator="\n",
        float_format="%.10g",
    )
    summary = (
        d.groupby(["model", "lo", "hi", "penalty"], dropna=False)[
            ["rmse", "calendar", "gain", "log_ratio"]
        ]
        .mean()
        .reset_index()
    )
    summary.to_csv(
        HERE / "forward_summary.csv",
        index=False,
        lineterminator="\n",
        float_format="%.10g",
    )
    risk = summary[(summary.lo == 31) & (summary.model == "adaptive")].sort_values(
        ["log_ratio", "penalty"], ascending=(True, False)
    )
    chosen = risk.iloc[0]
    print(
        "Forward late average",
        summary[summary.lo == 31].sort_values("rmse").round(6).to_string(index=False),
    )
    return float(chosen.penalty), float(chosen.log_ratio)


def save():
    penalty, risk = forward()
    w, stats = create(HISTORY)
    fit = dict(calendar=w.tolist(), response=slopes(stats, penalty))
    if FIT.exists():
        assert json.loads(FIT.read_bytes()) == fit
    else:
        dump(fit, FIT)
    result = dict(
        through=2016,
        years=HISTORY,
        penalty=penalty,
        adaptive_late_log_ratio=risk,
        late_candidate="dynamic",
        development_recommendation="calendar" if risk >= 0.0 else "dynamic",
        contributors=[k for k, a in zip(CALENDARS, w) if a > 1.0e-5],
        sources={
            k: sha(HERE / k)
            for k in [
                "development_arrays.json",
                "forward_summary.csv",
                "choose_calendar.py",
                "development.json",
                "assignments.csv",
            ]
        },
        parameters=sha(FIT),
    )
    dump(result, SUMMARY)
    print(result)
    print("Convex coefficients", list(zip(CALENDARS, np.round(w, 5))))
    print("Lead slopes", np.asarray(fit["response"]["adaptive"]).round(6))


def read():
    meta = json.loads(SUMMARY.read_bytes())
    assert all(sha(HERE / k) == v for k, v in meta["sources"].items())
    assert sha(FIT) == meta["parameters"]
    return json.loads(FIT.read_bytes())


if __name__ == "__main__":
    save()
