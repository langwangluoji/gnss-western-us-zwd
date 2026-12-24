"""Regression on changes across matched years, trained at reference folds alone."""

import sys
from functools import lru_cache
from itertools import combinations
import numpy as np
import pandas as pd

from stable_design import F, YEAR, REGIONS, Y, load, write, digest, table
from crossfit import data, YEARS
from cycle_fit import basis, parameters, calendar, PARAMETERS, FOLDS

sys.path.insert(0, str(Y / "anomalies"))
from difference import matched

BANDS = {"D8-30": (8, 30), "D31-90": (31, 90)}
LOSSES = ("paired", "ordinary")
PENALTIES = (1.0, 0.25, 0.0625, 0.015625)
DIM = 7
OUT = F / "change_parameters.json"


def window(x):
    v = np.lib.stride_tricks.sliding_window_view(x[1:], 90, axis=0)
    return v


def raw_inputs(h, B, sd):
    n = h["early"].shape[0]
    a = h["early"].astype(float).mean(-1) - window(B)[:n, :, :7].mean(-1)
    x = np.concatenate([h["weather"].astype(float), (a / sd)[..., None]], axis=-1)
    assert np.isfinite(x).all() and x.shape[-1] == DIM
    return x


def annual_center(history):
    n = next(iter(history.values())).shape[1]
    mat = 1.0e-6 * np.eye(5)
    rhs = np.zeros((5, n * DIM))
    for y, x in history.items():
        b = basis(y)[: len(x)]
        mat += b.T @ b
        rhs += b.T @ x.reshape(len(x), -1)
    return np.linalg.solve(mat, rhs).reshape(5, n, DIM)


def center(x, coef, y, index=None):
    b = basis(y)[: len(x)] if index is None else basis(y)[index]
    return x - np.einsum("ij,jsk->isk", b, coef, optimize=True)


def context(records, end, params):
    base = records[2017]
    scale = np.mean(base["sd"], axis=0, dtype=float)
    assert np.all((scale >= 9.9999) & (scale <= 80.0001))
    hist = {}
    levels = {}
    for y, h in records.items():
        if y >= end:
            continue
        B, _ = calendar(y, h, base, params)
        hist[y] = raw_inputs(h, B, scale)
        levels[y] = B
    assert tuple(hist) == tuple(range(2017, end))
    return scale, annual_center(hist), hist, levels


def dataset(records, end):
    params = parameters(end)
    scale, coef, raw, levels = context(records, end, params)
    d = {}
    for y, h in records.items():
        if y > end:
            continue
        if y == end:
            B, _ = calendar(y, h, records[2017], params)
            x = raw_inputs(h, B, scale)
        else:
            B = levels[y]
            x = raw[y]
        z = (h["obs"].astype(float) - B) / scale
        ok = np.isfinite(z)
        keep = ok.sum(0) >= 180
        d[y] = dict(
            X=center(x, coef, y),
            V=window(ok & keep),
            y=window(np.nan_to_num(z)),
            scale=scale,
        )
    return d


def subsets(u, v=None):
    # Stack endpoint moments over valid starts; all designs share the same masks.
    if v is None:
        return u["X"], u["V"], u["y"]
    left, right, a, b = u, v[0], v[1], v[2]
    i, j = matched(a, b)
    k = 1 / np.sqrt(2.0)
    return (
        (left["X"][i] - right["X"][j]) * k,
        left["V"][i] & right["V"][j],
        (left["y"][i] - right["y"][j]) * k,
    )


def endpoint(n, c, name):
    a, b = BANDS[name]
    ok = n[..., a - 1 : b]
    m = ok.sum(-1)
    used = m * 5 >= 4 * (b - a + 1)
    keep = used.sum(0) >= 30
    use = used & keep
    response = np.sum(c[..., a - 1 : b], axis=-1, where=ok) / np.maximum(m, 1)
    return use, response


def moment(X, valid, y):
    n = valid.sum(0)
    if not np.any(n):
        return None
    v = np.concatenate([X, y[..., None]], -1)
    weights = valid / np.maximum(n, 1)[None, :] / np.sum(n > 0)
    assert abs(weights.sum() - 1) < 1e-12
    t = v.reshape(-1, DIM + 1)
    return (t.T * weights.ravel()) @ t


def train_statistics(data, end):
    rows = []
    for region, v in data.items():
        yrs = tuple(k for k in v if k < end)
        for loss in LOSSES:
            pairs = combinations(yrs, 2) if loss == "paired" else ((k, k) for k in yrs)
            for a, b in pairs:
                x, n, c = subsets(v[a], (v[b], a, b) if a != b else None)
                for e in BANDS:
                    sel, y = endpoint(n, c, e)
                    m = moment(x, sel, y)
                    rows.append(
                        (
                            dict(
                                loss=loss,
                                region=region,
                                a=a,
                                b=b,
                                endpoint=e,
                                sites=int(sel.any(0).sum()),
                                cases=int(sel.sum()),
                            ),
                            m,
                        )
                    )
    return rows


def solve(rows, loss, e, lam):
    groups = []
    for region in REGIONS:
        m = [
            v
            for a, v in rows
            if v is not None
            and a["region"] == region
            and a["loss"] == loss
            and a["endpoint"] == e
        ]
        assert len(m) > 0
        groups.append(np.mean(m, axis=0))
    t = np.mean(groups, axis=0)
    A = t[:DIM, :DIM] + lam * np.eye(DIM)
    b = t[:DIM, -1]
    beta = np.linalg.solve(A, b)
    np.testing.assert_allclose(A @ beta, b, atol=1.0e-11, rtol=0)
    return beta


def current(x, s, b):
    assert x.ndim == 3 and x.shape[1:] == (len(s), DIM)
    return np.einsum("ijk,k->ij", x, np.asarray(b, dtype=float)) * s


def risk(d, b, period, B):
    mask, y = endpoint(d["V"], d["y"], period)
    a, k = BANDS[period]
    raw = current(d["X"], d["scale"], b)
    center = window(B)[..., a - 1 : k]
    valid = d["V"][..., a - 1 : k]
    delta = np.maximum(raw[..., None], -center)
    update = np.sum(delta, -1, where=valid) / np.maximum(1, valid.sum(-1))
    err = y * d["scale"] - update
    n = mask.sum(0)
    assert n.max() > 0

    def average(v):
        return (np.where(mask, v, 0.0).sum(0) / np.maximum(n, 1))[n > 0]

    return dict(
        sites=int(np.sum(n > 0)),
        cases=int(n.sum()),
        rmse=np.sqrt(average(err**2)).mean(),
        rms_update=np.sqrt(average(update**2).mean()),
        clipped=int((raw[..., None] + center < 0).sum()),
    )


def run():
    original = {reg: {y: data(reg, y, "train") for y in YEARS} for reg in REGIONS}
    results = []
    support = []
    coefficients = []
    final = {}
    for end in FOLDS:
        current_data = {r: dataset(d, end) for r, d in original.items()}
        moments = train_statistics(current_data, end)
        if end == YEAR:
            support = [a for a, v in moments]
        bases = {}
        if end != YEAR:
            bases = {
                r: calendar(end, d[end], d[2017], parameters(end))[0]
                for r, d in original.items()
            }
        for endpoint_name in BANDS:
            for loss in (*LOSSES, "zero"):
                for l in PENALTIES if loss != "zero" else (0.0,):
                    beta = (
                        solve(moments, loss, endpoint_name, l)
                        if loss != "zero"
                        else np.zeros(DIM)
                    )
                    meta = dict(year=end, loss=loss, endpoint=endpoint_name, penalty=l)
                    coefficients.append(
                        dict(**meta, **{f"b{j+1}": v for j, v in enumerate(beta)})
                    )
                    if end != YEAR:
                        for r in REGIONS:
                            d = current_data[r][end]
                            results.append(
                                dict(
                                    region=r,
                                    **meta,
                                    **risk(d, beta, endpoint_name, bases[r]),
                                )
                            )
                    else:
                        final[loss, endpoint_name, l] = beta
        print("fit", end, len(moments), flush=True)
    validation = pd.DataFrame(results)
    averages = validation.groupby(
        ["endpoint", "loss", "penalty"], as_index=False
    ).rmse.mean()
    selected = {}
    for loss in LOSSES:
        selected[loss] = {}
        for key in BANDS:

            def score(name, lam):
                a = averages[
                    (averages.loss == name)
                    & (averages.endpoint == key)
                    & (averages.penalty == lam)
                ]
                return float(a.rmse.item())

            l = min(PENALTIES, key=lambda x: (score(loss, x), -x))
            selected[loss][key] = dict(
                penalty=l,
                coef=final[loss, key, l].tolist(),
                forward_rmse=score(loss, l),
                forward_vs_zero=score("zero", 0.0) - score(loss, l),
            )
            print(loss, key, l, selected[loss][key]["forward_vs_zero"], flush=True)
    note = dict(
        calendars=digest(PARAMETERS),
        code=digest(F / "change_fit.py"),
        dates=digest(Y / "anomalies/difference.py"),
        forward=table(F / "change_forward.csv", validation),
        response=table(F / "change_coefficients.csv", pd.DataFrame(coefficients)),
        training=table(F / "change_support.csv", pd.DataFrame(support)),
        selected=selected,
    )
    print(write(OUT, note))


@lru_cache(1)
def estimate():
    d = load(OUT)
    assert (
        d["calendars"] == digest(PARAMETERS)
        and d["code"] == digest(F / "change_fit.py")
        and d["dates"] == digest(Y / "anomalies/difference.py")
    )
    return d["selected"]


if __name__ == "__main__":
    run()
