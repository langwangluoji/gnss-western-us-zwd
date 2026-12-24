"""Verify all locked point forecasts against the same daily support."""

from concurrent.futures import ProcessPoolExecutor
import argparse

import numpy as np
import pandas as pd

from archive_design import DOMAINS, YEARS, HERE, RAW, sha, dump
from calendar_inputs import labels
from issue_set import METHODS, trials
from transfer_scores import weekly, summarize
from verification import Panel, LEADS, ENDPOINTS, statistics, collapse, save_table
from spec import PRIMARY

EVIDENCE = HERE / "evidence"
WORK = RAW / "results"
KEY = (
    "season",
    "twelve",
    "harmonic",
    "split",
    "gru",
    "persistence",
    "project_early",
    "calendar",
    "early",
    "dynamic",
    "previous",
    "history",
    "no_early",
)
MODES = ("standard", "complete", "any")


class Evaluation(Panel):
    def __init__(self, c):
        from release_calendar import require_release

        require_release()
        m = c.manifest()
        assert sorted(m["methods"]) == sorted(METHODS)
        y = labels(c.region, c.year)
        info = c.info()
        super().__init__(c, synthetic=(info, {"variants": METHODS}, y))
        assert np.array_equal(info["names"], c.query().station)
        assert len(y) == self.n + 90 and self.n == len(c.orig)

    @property
    def methods(self):
        return METHODS

    def pred(self, name):
        return self.case.read(name)


def summarize_periods(d, fields):
    main = d[d.year.isin(YEARS)]
    assert main.panel.nunique() == len(DOMAINS) and main.year.nunique() == len(YEARS)
    z = summarize(main, fields)
    cols = ["sample", "mode", "model", *fields]
    avg = z.groupby(cols)
    metrics = ["rmse", "mae", "bias", "mse", "target"]
    t = avg[metrics].mean().assign(panel="equal", years=len(YEARS))
    assert (avg.size() == len(DOMAINS)).all()
    assert (z[z["mode"] != "complete"].years == len(YEARS)).all()
    short = avg.years.min() < len(YEARS)
    t.loc[short, metrics] = np.nan
    t.loc[short, "years"] = 0
    t["site_years"] = avg.site_years.sum()
    t["records"] = avg.records.sum()
    return pd.concat([z, t.reset_index()], ignore_index=True).drop(columns="sample")


def processing(p):
    windows = []
    week = []
    day = []
    for method in p.methods:
        u = p.pred(method)
        band = p.band(u)
        key = dict(panel=p.case.region, sample="pair", year=p.year, model=method)
        for mode in MODES:
            st = statistics(band, p.yband, p.keep(mode=mode))
            windows.append(
                pd.DataFrame(dict(**key, mode=mode, endpoint=ENDPOINTS, **collapse(st)))
            )
        st = statistics(u, p.yday, p.keep(daily=True))
        day.append(
            pd.DataFrame(
                dict(
                    **key,
                    mode="standard",
                    lead=np.arange(1, len(LEADS) + 1),
                    **collapse(st),
                )
            )
        )
        week.append(weekly(p, u).assign(**key, mode="standard"))
    obs = p.keep()[..., ENDPOINTS.index("D31-90")]
    counts = dict(
        panel=p.case.region,
        year=p.year,
        registered=len(p.names),
        origins=p.n,
        observations=int(p.nobs.sum()),
        obs_sites=int((p.nobs > 0).sum()),
        sites180=int((p.nobs >= 180).sum()),
        sites=int(obs.any(0).sum()),
        records=int(obs.sum()),
        days=p.year_days,
    )
    return [pd.concat(v, ignore_index=True) for v in [windows, week, day]], counts


def evaluate(c):
    result = processing(Evaluation(c))
    print(
        "assessment",
        c.region,
        c.year,
        result[1]["sites"],
        result[1]["records"],
        flush=True,
    )
    return result


def run(workers):
    from release_calendar import require_release

    require_release()
    WORK.mkdir(exist_ok=True, parents=True)
    counts = []
    stacks = [[], [], []]
    with ProcessPoolExecutor(workers) as pool:
        for d, count in pool.map(evaluate, trials()):
            counts.append(count)
            for a, b in zip(stacks, d):
                a.append(b)
    saves = {}
    for parts, name, fields in zip(
        stacks,
        ["windows", "weekly", "daily"],
        [["endpoint"], ["start", "stop"], ["lead"]],
    ):
        data = pd.concat(parts, ignore_index=True)
        assert not data.duplicated(["panel", "year", "mode", "model", *fields]).any()
        p = save_table(data, name, WORK)
        saves[name] = dict(records=len(data), sha256=sha(p))
        summary = summarize_periods(data, fields)
        if name == "windows":
            save_table(summary, name, EVIDENCE)
            save_table(
                data.query("mode=='complete'")[
                    [
                        "panel",
                        "year",
                        "model",
                        "endpoint",
                        "sites",
                        "records",
                        "rmse",
                        "mae",
                        "bias",
                    ]
                ],
                "complete_annual",
                EVIDENCE,
            )
            main = (data["mode"] == "standard") & data.endpoint.isin(
                ["D1", "D1-7", *PRIMARY]
            )
            save_table(data[main].drop(columns=["sample", "mode"]), "annual", EVIDENCE)
        else:
            save_table(
                summary[summary.model.isin(KEY)].drop(columns=["mode"]), name, EVIDENCE
            )
    save_table(pd.DataFrame(counts), "coverage", EVIDENCE)
    dump(saves, EVIDENCE / "point_archive.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=3, choices=range(1, 6))
    run(p.parse_args().workers)
