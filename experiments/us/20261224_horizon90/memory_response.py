"""Compare weather and variability memory around a frozen terrain climatology."""

import json
from concurrent.futures import ProcessPoolExecutor
import time

import numpy as np
import pandas as pd
from align import inputs, adjustments, fill
from background import evaluation_set
from bank import kernels
from compare import assess, windows
from daily import HERE, OUT, LAYOUTS, dump, sha
from filters import CLOCK, EARLY, direct, eval_subset, pooled
from scipy.linalg import solve
from season import annual
from separation import LEADS, compose, fast_linear
from state import DEV, FIT, get
from terrain_cycle import compose_calendar

CACHE = OUT / "terrain_cycle"
SPAN = [1, 7, 30, 90]
GROUPS = {
    "month": [12, 13],
    "terrain": [13, 14],
    "fast_month": [6, 7, 12, 13],
    "broad": [7, 13, 19],
    "multi": [6, 7, 8, 12, 13, 14, 18, 19, 20],
    "variability": [9, 10, 11, 15, 16, 17, 21, 22, 23],
    "combined": list(range(6, 24)),
}
FREE = "free"


def policy():
    b = json.loads((HERE / "terrain_selection.json").read_bytes())
    assert b["code"] == sha(HERE / "terrain_cycle.py")
    return b["fit"]


def variability(x, cut):
    """Daily absolute increments centered on their reference-only seasonal fit."""
    a = np.abs(np.diff(x, axis=0, prepend=np.full_like(x[:1], np.nan)))
    g = annual(np.arange(len(a)), 2)
    use = np.isfinite(a[:cut])
    pre = g[:cut]
    k = (
        use.astype(float).T @ (pre[:, :, None] * pre[:, None, :]).reshape(len(pre), 25)
    ).reshape(-1, 5, 5)
    t = np.nan_to_num(a[:cut]).T @ pre
    coef = np.linalg.solve(k + np.diag([0.1, 80.0, 80.0, 80.0, 80.0]), t[..., None])[
        ..., 0
    ]
    return a - g @ coef.T


def inputs_at(f, z, r, q):
    """Anomaly and variability by four trailing windows with a common pre-year reference."""
    cut = int(f["cut"])
    orig = f["orig"]
    assert cut <= orig[0] and orig[0] >= 365
    ref, coef, var, x = inputs(z[:cut], r, cut)
    assert np.array_equal(ref.station, f["refs"])
    a, valid = fill(x, ref, 0)
    b = adjustments(a, valid, cut, 6, 1)
    t = np.arange(orig[-1] + 1)
    ind = pd.Index(r.station).get_indexer(ref.station)
    assert np.all(ind >= 0)
    sd = np.sqrt(np.clip(annual(t, 2) @ var.T, 100.0, 6400.0))
    u = (z[: len(t), ind] - annual(t, 4) @ coef.T) / sd - annual(t, 1) @ b.T
    v = variability(u, cut)
    begin = orig[0] - 89
    w = kernels(q, ref)[0][:, [0, 3, 4]].reshape(-1, len(ref)).T
    groups = [[] for _ in SPAN]
    for data in (u[begin:], v[begin:]):
        den = np.isfinite(data).astype("f4") @ w
        num = np.nan_to_num(data).astype("f4") @ w
        value = np.divide(num, den, out=np.zeros_like(num), where=den >= 1e-6)

        def prefix(v):
            return np.vstack(
                [np.zeros((1, v.shape[1])), np.cumsum(v, axis=0, dtype=float)]
            )

        sums, counts = prefix(value), prefix(den >= 1.0e-6)
        i = orig - begin + 1
        for width, batch in zip(SPAN, groups):
            n = counts[i] - counts[i - width]
            total = sums[i] - sums[i - width]
            m = np.divide(total, n, out=np.zeros_like(total), where=n >= width * 0.5)
            local, regional, land = m.reshape(len(orig), len(q), 3).transpose(2, 0, 1)
            batch.extend([local - regional, regional, land - regional])
    return np.stack([y for gr in groups for y in gr], axis=-1).astype("f4")


def joined(f, x):
    n, m = x.shape[:2]
    return np.concatenate([x, f["bank"][:, :, 0], f["tail"].reshape(n, m, -1)], axis=-1)


def prep(job):
    yr, key = job
    z, r, q, _ = evaluation_set(yr, key)
    f = get(yr, key)
    selected = policy()
    d, _ = compose_calendar(z, r, q, f["orig"], int(f["cut"]), only=selected)
    x = inputs_at(f, z, r, q)
    assert np.isfinite(x).all()
    st = {}
    if yr in FIT:
        truth = windows(f["labels"])
        valid = np.isfinite(truth).all(-1)
        X = joined(f, x)[valid].astype(float)
        Y = (
            (truth[valid] - windows(d[selected])[valid]) / windows(f["scale"])[valid]
        ).astype(float)
        st = dict(A=X.T @ X, B=X.T @ Y, n=len(X))
    p = CACHE / f"{yr}_{key}.npz"
    np.savez(p, x=x, cycle=d[selected], **st)
    return [yr, key, sha(p)]


def year_statistics(years):
    stats = []
    for y in years:
        a, b, n = 0, 0, 0
        for k in LAYOUTS:
            with np.load(CACHE / f"{y}_{k}.npz") as d:
                a += d["A"]
                b += d["B"]
                n += int(d["n"])
        stats.append((a / n, b / n, n))
    return [np.stack(v) for v in zip(*stats)]


def smoother(direct=False):
    """Normalize over source leads. The terminal forecast has no zero restriction."""
    i = CLOCK[:, None]
    if direct:
        sd = np.clip((CLOCK - 2) * 0.32, 0.18, 14)
    else:
        sd = np.clip(CLOCK * 0.42, 5, 22)
    z = np.exp(-0.5 * ((i - CLOCK) / sd) ** 2)
    if not direct:
        z[:7] = 0
    return z / z.sum(0, keepdims=True)


def variants(years):
    a, b, n = year_statistics(years)
    result = {}
    for weight in ("annual", "pooled"):
        w = np.ones(len(n)) if weight == "annual" else n
        A = np.average(a, axis=0, weights=w)
        B = np.average(b, axis=0, weights=w)
        for mode, ix in GROUPS.items():
            response = solve(
                A[np.ix_(ix, ix)] + 0.1 * np.eye(len(ix)), B[ix], assume_a="pos"
            )
            for tag in ("smooth", "constant"):
                c = np.zeros_like(B[:24])
                if tag == "smooth":
                    c[ix] = response @ smoother()
                else:
                    c[ix] = response[:, 7:].mean(1, keepdims=True)
                result[f"{mode}_{weight}_{tag}"] = c.astype("f4")
        if weight == "annual":
            # Unrestricted in lead, with regularization and lead smoothing but no taper.
            penalty = np.repeat([0.1, 0.015, 0.005], [24, 14, 56])
            v = solve(A + np.diag(penalty), B, assume_a="pos")
            result[FREE] = (v @ smoother(True)).astype("f4")
    return result


def unconstrained(f, x, beta):
    return np.maximum(
        0.0, windows(f["season"]) + windows(f["scale"]) * (joined(f, x) @ beta)
    )


def evaluate(yr):
    years = [y for y in FIT if y < yr]
    models = variants(years)
    fast = direct(pooled(years), end=1)
    rows = []
    for key in LAYOUTS:
        step = 4 if yr in FIT else 1
        f = eval_subset(get(yr, key), step)
        with np.load(CACHE / f"{yr}_{key}.npz") as d:
            f["season"] = d["cycle"][:, ::step]
            x = d["x"][:, ::step]
        h = fast_linear(f, fast)

        def add(name, yp):
            rows.append(dict(year=yr, layout=key, name=name, **assess(f, yp)))

        add("terrain", windows(f["season"]))
        add("fast", compose(f, h, 0.0))
        for name, c in models.items():
            if name == FREE:
                add(name, unconstrained(f, x, c))
            else:
                add(name, compose(f, h, x @ c))
    return rows


def summarize(df):
    v = df.groupby(["name", "year"])[LEADS].mean()
    f = v.xs("fast", level="name")
    log = np.log(v.div(f, level="year")).mean(1)
    d = v["D31-90"].sub(f["D31-90"], level="year")
    out = v.groupby("name").mean()
    out["score"] = log.groupby("name").mean()
    out["wins"] = (d < 0).groupby("name").sum()
    for tag, yr in [("early", EARLY), ("later", DEV)]:
        use = v.index.get_level_values("year").isin(yr)
        out[tag] = log[use].groupby("name").mean()
        out["tail_" + tag] = d[use].groupby("name").mean()
    out["passes"] = (
        (out.early < 0)
        & (out.later < 0)
        & (out["D31-90"] < out.at["fast", "D31-90"])
        & (out.tail_later < 0)
        & (out.wins >= 5)
        & (~out.index.isin([FREE, "terrain", "fast"]))
    )
    out = out.sort_values("score")
    out.to_csv(HERE / "memory_risk.csv", float_format="%.9f")
    print(out.head(6).round(5).to_string(), flush=True)
    eligible = out[out.passes]
    return None if not len(eligible) else eligible.index[0]


def screen():
    start = time.monotonic()
    CACHE.mkdir(exist_ok=True)
    rows, digests = [], []
    with ProcessPoolExecutor(3) as pool:
        for v in pool.map(prep, [(y, k) for y in FIT + DEV for k in LAYOUTS]):
            digests.append(v)
            print(*v[:2], round(time.monotonic() - start, 1), flush=True)
        pd.DataFrame(digests, columns=["year", "layout", "sha256"]).to_csv(
            HERE / "memory_inputs.csv", index=False
        )
        for v in pool.map(evaluate, EARLY + DEV):
            rows.extend(v)
            print(
                "evaluated",
                v[0]["year"],
                round(time.monotonic() - start, 1),
                flush=True,
            )
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "memory_dev.csv", index=False, float_format="%.8f")
    chosen = summarize(df)
    beta = variants(FIT)
    record = dict(
        calendar=policy(),
        selected=chosen,
        checked=sha(HERE / "memory_risk.csv"),
        source=sha(HERE / "memory_response.py"),
        digest=sha(HERE / "memory_inputs.csv"),
        plan=sha(HERE / "refinement_plan.json"),
    )
    if chosen:
        record["selected_weights"] = {
            str(j): v.tolist() for j, v in enumerate(beta[chosen]) if np.any(v)
        }
    dest = CACHE / "response.npz"
    np.savez(
        dest,
        free=beta[FREE],
        memory=beta[chosen] if chosen else np.zeros((24, 90), dtype="f4"),
    )
    record["weights"] = sha(dest)
    dump(record, HERE / "memory_selection.json")
    print("selected", chosen, flush=True)


if __name__ == "__main__":
    screen()
