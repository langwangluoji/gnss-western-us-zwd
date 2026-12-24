"""A partially pooled distributed-lag model for daily anomalies.
Shrink interactions with station attributes more strongly than the network mean.
"""

import numpy as np
import pandas as pd
from bank import LAGS, NCHAN
from compare import DEV, FIT, assess, open_set, windows
from daily import HERE, LAYOUTS, OUT
from scipy.linalg import solve

STRUCT = OUT / "structures"


def variates(f):
    n, m = f["mu"][:-90].shape
    # All modifiers are known at issue time. Never use the future missingness pattern.
    h, x, y, c, r, gx, gy, tpi = f["coords"].T
    land = np.stack(
        [(h - 0.9) / 0.8, (c - 1.4) / 0.95, (r - 0.7) / 0.6, gx * 8, gy * 8, tpi * 3],
        axis=-1,
    )
    land = np.clip(land, -2.5, 2.5)
    u = f["aux"]
    density = np.stack([(u[:, :, 5] - 1.05) * 1.4, (u[:, :, 0] - 0.9) * 3], axis=-1)
    return np.broadcast_to(land[None], (n, m, 6)), density


# Number of preceding days in each exclusive interval, last year partitioned exactly.
LENGTH = np.array([b - a + 1 for a, b in LAGS])
SCALE = np.repeat(np.clip(LENGTH**0.35, 1, 4), NCHAN).astype("f4")


def response_features(f, select=None):
    land, density = variates(f)
    obs = f["bank"]
    if select is not None:
        land, density, obs = land[select], density[select], obs[select]
    shape = obs.shape[:-2]
    # Copies are small and the high-frequency directions can be removed independently.
    local = obs[..., 0, 0]
    current = obs[..., 0, :]
    prev = obs[..., 1, :]
    weekly = (obs[..., :4, :] * LENGTH[:4, None]).sum(-2) / 7.0
    year = (obs * LENGTH[:, None]).sum(-2) / 365.0
    mid = (obs[..., 4:8, :] * LENGTH[4:8, None]).sum(-2) / 83.0
    remote = (obs[..., 8:, :] * LENGTH[8:, None]).sum(-2) / 275.0
    vector = np.stack(
        [
            current[..., 0],
            current[..., 1] - current[..., 0],
            current[..., 4] - current[..., 0],
            current[..., 6] - current[..., 7],
            current[..., 8] - current[..., 9],
            current[..., 2] - current[..., 0],
            current[..., 0] - prev[..., 0],
            weekly[..., 1],
            mid[..., 1] * 2,
            remote[..., 1] * 3,
            remote[..., 2] * 3,
            weekly[..., 3],
        ],
        axis=-1,
    ).astype("f4")

    def slopes(mod):
        return np.clip(
            (vector[..., None, :] * mod[..., None]).reshape(*shape, -1), -10, 10
        )

    return {
        "history": obs.reshape(*shape, -1) * SCALE,
        "terrain": slopes(land),
        "density": slopes(density),
        "slow": year[..., 0, None].astype("f4"),
        "drift": year.astype("f4"),
        "short": obs[..., :4, :].reshape(*shape, -1),
        "local": local[..., None],
        "weekly": weekly.astype("f4"),
    }


def matrix(x):
    return np.concatenate(list(x.values()), axis=-1)


def column_map(x):
    i = 0
    ind = {}
    for k, v in x.items():
        ind[k] = np.arange(i, i + v.shape[-1])
        i += v.shape[-1]
    return ind


def annual_stats():
    STRUCT.mkdir(exist_ok=True)
    for yr in FIT:
        path = STRUCT / f"fit{yr}.npz"
        if path.exists():
            continue
        n = 0
        for key in LAYOUTS:
            f = open_set(yr, key)
            target = windows(f["labels"])
            ok = np.isfinite(target).all(-1)
            x = response_features(f, ok)
            mat = matrix(x).astype(float)
            y = (target[ok] - windows(f["mu"])[ok]) / windows(f["scale"])[ok]
            if n == 0:
                A = mat.T @ mat
                B = mat.T @ y
            else:
                A += mat.T @ mat
                B += mat.T @ y
            n += len(mat)
        np.savez(path, A=A, B=B, n=n, **column_map(x))
        print(yr, n, flush=True)


def read_stats(years=FIT):
    src = []
    for yr in years:
        with np.load(STRUCT / f"fit{yr}.npz") as f:
            src.append(dict(f))
    return {
        k: sum(row[k] for row in src) if k in ("A", "B", "n") else src[0][k]
        for k in src[0]
    }


def fit(stat, terms, mask=None):
    ix = np.concatenate([stat[k] for k in terms])
    penalty = np.concatenate([np.full(len(stat[k]), v) for k, v in terms.items()])
    if mask is not None:
        valid = np.isin(ix, mask)
        ix = ix[valid]
        penalty = penalty[valid]
    a = stat["A"][np.ix_(ix, ix)] / stat["n"]
    b = stat["B"][ix] / stat["n"]
    beta = np.zeros_like(stat["B"])
    beta[ix] = solve(a + np.diag(penalty), b, assume_a="pos")
    return beta


def controls(st):
    return dict(
        slow_local=fit(st, {"slow": 0.0001}),
        slow_network=fit(st, {"drift": 0.001}),
        slow_plus_week=fit(st, {"drift": 0.001, "short": 0.01}),
        old_only=fit(st, {"history": 0.03}, st["history"][NCHAN * 8 :]),
        past_month=fit(st, {"history": 0.03}, st["history"][: NCHAN * 6]),
        early_only=fit(st, {"history": 0.03}, st["history"][: NCHAN * 4]),
        no_current=fit(st, {"history": 0.03}, st["history"][NCHAN:]),
        no_direction=fit(
            st, {"history": 0.03}, st["history"].reshape(-1, NCHAN)[:, :6].ravel()
        ),
    )


def predict_response(f, x, coef):
    i = np.where(np.any(coef != 0, axis=1))[0]
    z = x[..., i] @ coef[i].astype("f4")
    return np.maximum(0.0, windows(f["mu"]) + z * windows(f["scale"]))


def grid():
    st = read_stats()
    coeff = controls(st)
    for r in [0.003, 0.03, 0.3]:
        coeff[f"pool_{r}"] = fit(st, {"history": r})
        for d in [0.003, 0.03, 0.3, 3.0]:
            coeff[f"adapt_{r}_{d}"] = fit(
                st, {"history": r, "terrain": d, "density": d}
            )
    for term in ["terrain", "density"]:
        coeff[term] = fit(st, {"history": 0.03, term: 0.03})
    rows = []
    for yr in DEV:
        for k in LAYOUTS:
            f = open_set(yr, k)
            x = matrix(response_features(f))
            for name, b in coeff.items():
                yhat = predict_response(f, x, b)
                rows.append(dict(yr=yr, layout=k, name=name, **assess(f, yhat)))
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "response_dev.csv", index=False, float_format="%.7f")
    print(
        df.groupby("name")[["D1", "D2-7", "D30", "D90", "D1-30", "D1-90", "D31-90"]]
        .mean()
        .sort_values("D1-90")
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    annual_stats()
    grid()
