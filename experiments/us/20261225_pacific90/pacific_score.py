"""Daily, weekly, window and intervention estimates for the Pacific comparison."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from pacific_frame import RAW, HERE, PERIOD, REGIONS, dump, sha
from pacific_inputs import observations
from pacific_issue import cases, METHODS
from pacific_lock import released
from score_calendar import processing, summarize_periods
from verification import Panel, save_table, ENDPOINTS
from spec import PRIMARY

EVIDENCE = HERE / "evidence"
WORK = RAW / "results"


class Evaluation(Panel):
    def __init__(self, c, length="full"):
        released()
        assert sorted(c.manifest()["methods"]) == sorted(METHODS)
        super().__init__(
            c,
            length=length,
            synthetic=(
                c.info(),
                dict(variants=METHODS),
                observations(c.region, c.year),
            ),
        )

    @property
    def methods(self):
        return METHODS

    def pred(self, name):
        return self.case.read(name)[: self.n]


def attribution(p):
    """Use exact changes of window means after the nonnegative limit."""
    vals = {
        k: p.band(p.pred(k))
        for k in ("calendar", "regional", "extended", "delayed", "early")
    }
    rows = []
    for key in PRIMARY:
        j = ENDPOINTS.index(key)
        keep = p.keep()[..., j]
        target = p.yband[..., j]

        def average(a):
            n = keep.sum(0)
            return (np.where(keep, a, 0.0).sum(0)[n > 0] / n[n > 0]).mean()

        for base, name in [
            ("regional", "extended"),
            ("calendar", "regional"),
            ("calendar", "extended"),
            ("delayed", "extended"),
            ("calendar", "early"),
        ]:
            e = target - vals[base][..., j]
            x = vals[name][..., j] - vals[base][..., j]
            cross = average(2 * x * e)
            cost = average(x * x)
            delta = average(e * e) - average((x - e) ** 2)
            assert abs(delta - (cross - cost)) < 1.0e-7
            rows.append(
                dict(
                    panel=p.case.region,
                    year=p.year,
                    endpoint=key,
                    baseline=base,
                    model=name,
                    cross=cross,
                    cost=cost,
                    mse_gain=delta,
                    mean_shift=average(x),
                    update_rms=np.sqrt(cost),
                )
            )
    return pd.DataFrame(rows)


def evaluate(c):
    full = Evaluation(c)
    main, count = processing(full)
    attrib = attribution(full)
    old = Evaluation(c, "main")
    reduced, _ = processing(old)
    sensitivity = reduced[0].query("mode=='standard'").assign(mode="within_year")
    main[0] = pd.concat([main[0], sensitivity], ignore_index=True)
    print("scored", c.region, c.year, count["sites"], count["records"], flush=True)
    return main, count, attrib


def run(workers):
    released()
    WORK.mkdir(parents=True, exist_ok=True)
    stacks = [[], [], []]
    counts = []
    attr = []
    with ProcessPoolExecutor(workers) as pool:
        for vals, count, a in pool.map(evaluate, cases()):
            for v, p in zip(stacks, vals):
                v.append(p)
            counts.append(count)
            attr.append(a)
    saves = {}
    for out, name, fields in zip(
        stacks,
        ["windows", "weekly", "daily"],
        [["endpoint"], ["start", "stop"], ["lead"]],
    ):
        d = pd.concat(out, ignore_index=True)
        assert not d.duplicated(["panel", "year", "mode", "model", *fields]).any()
        assert set(d.year) == set(PERIOD) and set(d.panel) == set(REGIONS)
        p = save_table(d, name, WORK)
        saves[name] = dict(rows=len(d), sha256=sha(p))
        z = summarize_periods(d, fields)
        if name == "windows":
            mask = (d["mode"] == "standard") & d.endpoint.isin(["D1", "D1-7", *PRIMARY])
            save_table(d[mask].drop(columns=["sample", "mode"]), "annual", EVIDENCE)
        else:
            z = z.drop(columns="mode")
        save_table(z, name, EVIDENCE)
    save_table(pd.DataFrame(counts), "coverage", EVIDENCE)
    z = pd.concat(attr, ignore_index=True)
    save_table(z, "attribution_years", EVIDENCE)
    u = (
        z.drop(columns=["year", "update_rms"])
        .groupby(["panel", "endpoint", "baseline", "model"])
        .mean()
        .reset_index()
    )
    u["update_rms"] = np.sqrt(u.cost)
    save_table(u, "attribution", EVIDENCE)
    dump(saves, EVIDENCE / "archive.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 6))
    run(parser.parse_args().workers)
