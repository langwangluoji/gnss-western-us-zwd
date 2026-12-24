"""Add October through December 2025 issue dates before accessing target labels."""

import argparse
import json

import numpy as np
import pandas as pd
import torch
from daily import HERE, OUT, T0, dump, sha
from forecast import Model, setup
from memory_response import CACHE
from refined import produce
from spec import Case, YEARS
from state import calendar, source
from verification import Panel, statistics, collapse, save_table, ENDPOINTS, VERIFY

ROOT = OUT / "quarters"
SITES = ("original", "additional")
STANDARD = (
    "season",
    "split",
    "persistence",
    "fast_only",
    "ridge",
    "innovation",
    "aligned",
    "linear",
    "prior_year",
)
EXTRA = ("terrain", "terrain_fast", "free", "fixed_mix")
METHODS = STANDARD + EXTRA


def fixed(year):
    dates = pd.DatetimeIndex([pd.Timestamp(year, mo, 1) for mo in (1, 4, 7, 10)])
    return (dates - T0).days.to_numpy()


def make():
    torch.set_num_threads(3)
    rows = []
    m = Model()
    selection = json.loads((HERE / "memory_selection.json").read_bytes())
    assert sha(CACHE / "response.npz") == selection["weights"]
    with np.load(CACHE / "response.npz") as a:
        response = dict(a)
    for tag in SITES:
        c = Case(tag, 2025)
        dest = ROOT / tag
        dest.mkdir(exist_ok=True, parents=True)
        r, z, h = source("ngl", c.key, c.year)
        o = calendar(c.year, True)
        assert o[-1] + 1 == len(z) == len(h)
        q = c.query()
        f = setup(z, h, r, q, o)
        more, _ = produce(z, h, r, q, o, m, response, selection)
        np.testing.assert_array_equal(c.info()["names"], q.station)
        np.testing.assert_array_equal(c.info()["origins"], o[:-90])

        def check(name, pred):
            if name in EXTRA:
                early = np.load(
                    OUT / "refined" / c.path.name / (name + ".npy"), mmap_mode="r"
                )
            else:
                early = c.read(name)
            assert pred.shape == (365, len(q), 90)
            a = np.abs(pred[:-90] - early)
            assert a.max() < 0.005 and np.isfinite(pred).all() and pred.min() >= 0
            out = dest / (name + ".npy")
            np.save(out, np.ascontiguousarray(pred[-90:], dtype="f4"))
            rows.append(
                dict(
                    region=tag,
                    model=name,
                    origins=90,
                    n=len(q),
                    sha256=sha(out),
                    replay_max_mm=float(a.max()),
                )
            )

        for name, p in m.results(f, z, h, r, q, STANDARD, 2022):
            check(name, p)
        for name in EXTRA:
            check(name, more[name])
        print(tag, len(rows), max(a["replay_max_mm"] for a in rows), flush=True)
    dump(
        dict(
            files=rows,
            source=sha(HERE / "quarters.py"),
            plan=sha(HERE / "quarter_plan.json"),
        ),
        HERE / "quarter_archive.json",
    )


def panel(tag, yr):
    if yr < 2025:
        p = Panel(Case(tag, yr), length="full")
        return p, p.pred
    c = Case(tag, 2025)
    old = Panel(c)
    new = Panel(Case(tag, 2026))
    assert np.array_equal(old.names, new.names)
    frame = old.f.copy()
    frame["origins"] = calendar(2025, True)
    # Reuse the standard panel arithmetic, adding verification days only.
    early = old.y.shape[0] - 90
    assert early == 275 and np.all(np.diff(frame["origins"]) == 1)
    labels = np.vstack((old.y, new.y[:90]))
    p = Panel(c, length="full", synthetic=(frame, old.manifest, labels))
    assert p.y.shape == (p.n + 90, p.m)
    np.testing.assert_array_equal(p.nobs, old.nobs)

    def pred(name):
        file = ROOT / tag / (name + ".npy")
        newpart = np.load(file, mmap_mode="r")
        return np.concatenate([old.pred(name), newpart], axis=0)

    return p, pred


def audit():
    from freeze import require_seal

    require_seal()
    cases, stats = [], []
    assert (np.diff(np.concatenate([fixed(y) for y in YEARS])) >= 90).all()
    for tag in SITES:
        for yr in YEARS:
            p, read = panel(tag, yr)
            assert np.array_equal(p.o, calendar(yr, True))
            pos = np.flatnonzero(np.isin(p.o, fixed(yr)))
            assert np.array_equal(p.o[pos], fixed(yr))
            for name in METHODS:
                y = p.band(read(name))
                for mode in ("standard", "complete"):
                    valid = p.keep(mode=mode)
                    common = dict(region=tag, year=yr, model=name, mode=mode)
                    for period, ix in (("all", slice(None)), ("quarterly", pos)):
                        st = statistics(y[ix], p.yband[ix], valid[ix])
                        stats.append(
                            pd.DataFrame(
                                dict(
                                    **common,
                                    period=period,
                                    endpoint=ENDPOINTS,
                                    **collapse(st),
                                )
                            )
                        )
                    for t in pos:
                        ok = valid[t]
                        n = ok.sum(0)
                        e = np.where(ok, y[t] - p.yband[t], 0.0)
                        cases.append(
                            pd.DataFrame(
                                dict(
                                    **common,
                                    issue=p.dates[t].date().isoformat(),
                                    endpoint=ENDPOINTS,
                                    sites=n,
                                    spatial_rmse=np.sqrt(
                                        (e**2).sum(0) / np.where(n > 0, n, np.nan)
                                    ),
                                    spatial_mae=np.abs(e).sum(0)
                                    / np.where(n > 0, n, np.nan),
                                    spatial_bias=e.sum(0) / np.where(n > 0, n, np.nan),
                                )
                            )
                        )
            print(tag, yr, p.n, len(stats), flush=True)
    all_st = pd.concat(stats, ignore_index=True)
    summary = (
        all_st.groupby(["region", "period", "mode", "model", "endpoint"])[
            ["rmse", "bias", "mae", "pooled_rmse"]
        ]
        .mean()
        .reset_index()
    )
    all_cases = pd.concat(cases, ignore_index=True)
    save_table(summary, "quarter_summary")
    save_table(all_st, "quarter_years", VERIFY)
    save_table(all_cases, "quarter_starts", VERIFY)
    selection = all_cases.query(
        "region=='original' and mode=='standard' and model in ('season','split','persistence','fast_only','terrain','terrain_fast','free')"
    )
    tab = selection.pivot(
        index=["issue", "endpoint", "sites"], columns="model", values="spatial_rmse"
    )
    tab["gain"] = tab.season - tab.split
    save_table(tab.reset_index(), "quarter_spatial")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["issue", "verify"])
    args = parser.parse_args()
    if args.action == "issue":
        make()
    else:
        audit()
