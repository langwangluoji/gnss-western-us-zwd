"""Stronger seasonal control: circular smoothing of reference-only daily anomalies."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from analogue import basis
from background import evaluation_set
from compare import assess, windows
from daily import HERE, LAYOUTS
from filters import BASE_KEYS, EARLY, eval_subset
from season import YEAR
from state import DEV, FIT, get


def smoothed(v, coverage, cut, days, width, channel, years=12):
    # All usable years end before January of the evaluation year.
    start = max(0, cut - int(np.rint(years * YEAR)))
    prev = np.arange(start, cut)
    slot = np.rint(np.mod(prev / YEAR, 1.0) * 366).astype(int) % 366
    valid = coverage[start:cut, :, channel] >= 0.03
    x = v[start:cut, :, channel]
    values = np.zeros((366, x.shape[1]))
    normalizer = np.zeros_like(values)
    np.add.at(values, slot, np.where(valid, x, 0.0))
    np.add.at(normalizer, slot, valid.astype(float))
    # Gaussian kernel in days on an annual circle.
    u = days[:, None] / YEAR - np.arange(366) / 366.0
    delta = np.abs((u - np.rint(u)) * YEAR)
    w = np.exp(-0.5 * (delta / width) ** 2)
    num = w @ values
    den = w @ normalizer
    return np.divide(num, den, out=np.zeros_like(num), where=den >= 10).astype("f4")


def controls(f, z, r, q, configs):
    orig = f["orig"]
    cut = int(f["cut"])
    v, coverage, _, _ = basis(z[:cut], r, q, cut, np.array([cut - 1]))
    days = np.arange(orig[0], orig[-1] + 91)
    for name, (width, channel, years) in configs.items():
        value = smoothed(v, coverage, cut, days, width, channel, years)
        yield name, value


def choices():
    return {
        f"s{width}_k{channel}_y{years}": (width, channel, years)
        for width in (7, 14, 21, 30, 45, 90)
        for channel in (0, 1, 2, 3)
        for years in (6, 12)
        if channel == 1 or width == 21 or (channel == 2 and years == 12)
    }


def screen(job):
    yr, key = job
    stride = 4 if yr in FIT else 1
    f = eval_subset(get(yr, key), stride)
    z, r, q, _ = evaluation_set(yr, key)
    q = q.iloc[::stride].reset_index(drop=True)
    assert (f["stations"] == q.station.values).all()
    rows = []
    for name, c in controls(f, z, r, q, choices()):
        pred = np.maximum(0.0, f["mu"] + c * f["scale"])
        rows.append(dict(year=yr, layout=key, name=name, **assess(f, windows(pred))))
    return rows


if __name__ == "__main__":
    rows = []
    with ProcessPoolExecutor(3) as pool:
        for g in pool.map(screen, [(y, k) for y in EARLY + DEV for k in LAYOUTS]):
            rows.extend(g)
            print(g[-1]["year"], g[-1]["layout"], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "cycle_dev.csv", index=False, float_format="%.6f")
    a = pd.read_csv(HERE / "analogue_dev.csv")
    m = pd.concat([df, a[a.name.isin(["date_matched", "seasonal", "tau8"])]])
    v = m.groupby(["name", "year"])[BASE_KEYS].mean()
    rel = np.log(v.div(v.xs("seasonal", level="name"), level="year"))
    a = rel[["D30", "D90", "D1-30", "D1-90", "D31-90"]].mean(1)
    out = v.groupby("name").mean()
    out["score"] = a.groupby("name").mean()
    out["early"] = a[a.index.get_level_values("year") <= 2016].groupby("name").mean()
    out["later"] = a[a.index.get_level_values("year") >= 2017].groupby("name").mean()
    print(out.sort_values("score").round(5).to_string())
    out.to_csv(HERE / "cycle_risk.csv", float_format="%.7f")
