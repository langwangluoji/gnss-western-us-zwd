"""Verify all pre-issued paths with the first study's station and window rules."""

from functools import lru_cache

import numpy as np
import pandas as pd

from transfer_setup import HERE, ROOT, sha
from casework import frames, record
from observations import truth
from out_profiles import fetch, SENS
from refit import selection
from verification import ENDPOINTS, SAMPLES, Panel, collapse, statistics, save_table
from spec import PRIMARY
from daily import dump

EVIDENCE = HERE / "evidence"
SCRATCH = ROOT / "scoring"
SHORTS = ("D1", "D2-7", "D1-7")
WEEKS = [(i, min(i + 6, 90)) for i in range(1, 91, 7)]
REPORT = (*SHORTS, "D8-14", "D15-30", *PRIMARY, "D31-60", "D61-90", "D8-30", "D8-90")


@lru_cache(maxsize=1)
def chosen():
    d = selection()
    return "project_" + d["selected"]


def key_names():
    return list(
        dict.fromkeys(
            [
                "season",
                "split",
                "gru",
                "persistence",
                "harmonic",
                "twelve",
                "ridge",
                "gru_zero",
                "gru_history",
                "anchor",
                "project_early",
                chosen(),
                "long_gru",
                "long_gru_recent",
                "long_gru_today",
            ]
        )
    )


class TestPanel(Panel):
    def __init__(self, case, sample="pair"):
        from embargo import require_release

        require_release()
        assert case.soundings or sample == "pair"
        y = fetch(case, sample) if case.soundings else truth(case.region, case.year)
        data = case.info()
        tags = record(case, "core")["methods"] + record(case, "response")["methods"]
        assert len(tags) == len(set(tags))
        assert "project_early" in tags and chosen() in tags
        super().__init__(case, sample, synthetic=(data, {"variants": tags}, y))
        assert np.array_equal(self.names, case.query().station.values)
        assert self.yday.shape == (self.n, self.m, 90)

    def pred(self, name):
        assert name in self.manifest["variants"]
        u = self.case.read(name)
        if u.shape[-1] == 7:
            if "_base" not in self.__dict__:
                self._base = np.asarray(self.case.read("anchor"))
            v = self._base.copy()
            v[..., :7] = u
            return v
        return u

    @property
    def methods(self):
        return list(self.manifest["variants"])

    def allowed(self, tag):
        return SHORTS if tag.startswith("near_") else ENDPOINTS


def weekly(p, forecast):
    base = 60 if p.case.soundings else 180
    minimum = 10 if p.case.soundings else 30
    results = []
    for low, high in WEEKS:
        sl = slice(low - 1, high)
        valid = p.valid[..., sl]
        n = valid.sum(-1)
        keep = n >= 0.8 * (high - low + 1)
        keep &= ((p.nobs >= base) & (keep.sum(0) >= minimum))[None]
        den = np.maximum(n, 1)

        def av(t):
            return np.where(valid, t[..., sl], 0.0).sum(-1, dtype="f8") / den

        st = statistics(av(forecast)[..., None], av(p.yday)[..., None], keep[..., None])
        results.append(
            dict(start=low, stop=high, **{k: v[0] for k, v in collapse(st).items()})
        )
    return pd.DataFrame(results)


def tabulate(p, mode="standard"):
    base = key_names()
    tags = p.methods if (mode == "standard" and p.sample == "pair") else base
    years = []
    daily = []
    week = []
    for tag in tags:
        y = p.pred(tag)
        key = dict(panel=p.case.key, sample=p.sample, year=p.year, model=tag, mode=mode)
        idx = [ENDPOINTS.index(k) for k in p.allowed(tag)]
        st = statistics(
            p.band(y)[..., idx], p.yband[..., idx], p.keep(mode=mode)[..., idx]
        )
        years.append(pd.DataFrame(dict(**key, endpoint=p.allowed(tag), **collapse(st))))
        if (
            mode == "standard"
            and p.sample == "pair"
            and "_s17" not in tag
            and "_s42" not in tag
            and "_s73" not in tag
        ):
            k = 7 if tag.startswith("near_") else 90
            st = statistics(y[..., :k], p.yday[..., :k], p.keep(daily=True)[..., :k])
            daily.append(
                pd.DataFrame(dict(**key, lead=np.arange(1, k + 1), **collapse(st)))
            )
            if tag in base:
                week.append(weekly(p, y).assign(**key))
    return years, daily, week


def summarize(data, fields):
    keys = ["panel", "sample", "mode", "model", *fields]
    vals = [
        "rmse",
        "mae",
        "bias",
        "mse",
        "target",
        "pooled_rmse",
        "pooled_mae",
        "pooled_bias",
    ]
    results = data.groupby(keys, dropna=False)
    avg = results[vals].mean()
    avg["site_years"] = results.sites.sum()
    avg["records"] = results.records.sum()
    avg["years"] = results.rmse.count()
    return avg.reset_index()


def process(c):
    samples = (
        ["pair"]
        if not c.soundings
        else [*SAMPLES, *([*SENS] if c.year <= 2019 else [])]
    )
    out = [[], [], []]
    counts = []
    for sample in samples:
        p = TestPanel(c, sample)
        mask = p.keep()
        counts.append(
            dict(
                panel=c.key,
                year=c.year,
                sample=sample,
                days=p.year_days,
                registered=len(p.names),
                origins=p.n,
                observations=int(p.nobs.sum()),
                any_days=int((p.nobs > 0).sum()),
                eligible=int((p.nobs >= (60 if c.soundings else 180)).sum()),
                sites_d31_90=int(mask[..., ENDPOINTS.index("D31-90")].any(0).sum()),
                records_d31_90=int(mask[..., ENDPOINTS.index("D31-90")].sum()),
            )
        )
        for mode in (
            ["standard", "complete", "any"] if sample == "pair" else ["standard"]
        ):
            if not p.keep(mode=mode).any():
                continue
            for container, arr in zip(out, tabulate(p, mode)):
                container.extend(arr)
    print(c.path.name, counts[0]["eligible"], counts[0]["records_d31_90"], flush=True)
    return [pd.concat(d, ignore_index=True) for d in out], counts


def write_local(table, name):
    path = SCRATCH / (name + ".csv")
    table.to_csv(path, index=False)
    return dict(file=path.name, records=len(table), sha256=sha(path))


def run():
    from embargo import require_release

    require_release()
    SCRATCH.mkdir(exist_ok=True, parents=True)
    acc = [[], [], []]
    counts = []
    for c in frames():
        tables, n = process(c)
        counts.extend(n)
        for obj, item in zip(acc, tables):
            obj.append(item)
    allstats, days, week = [pd.concat(p, ignore_index=True) for p in acc]
    save_table(pd.DataFrame(counts), "availability", EVIDENCE)
    summary = summarize(allstats, ["endpoint"])
    save_table(
        summary[(summary["mode"] == "standard") & (summary["sample"] == "pair")],
        "windows",
        EVIDENCE,
    )
    save_table(
        summary[(summary["mode"] != "standard") | (summary["sample"] != "pair")],
        "sensitivity",
        EVIDENCE,
    )
    annual = allstats[
        (allstats["mode"] == "standard")
        & (allstats["sample"] == "pair")
        & allstats.model.isin(key_names())
        & allstats.endpoint.isin(["D1", "D1-7", *PRIMARY])
    ]
    cols = [
        "panel",
        "year",
        "model",
        "endpoint",
        "sites",
        "records",
        "rmse",
        "mae",
        "bias",
        "mse",
    ]
    save_table(annual[cols], "annual", EVIDENCE)
    daily = summarize(days, ["lead"])
    cols = [
        "panel",
        "model",
        "lead",
        "rmse",
        "mae",
        "bias",
        "site_years",
        "records",
        "years",
    ]
    save_table(daily[daily.model.isin(key_names())][cols], "daily", EVIDENCE)
    save_table(summarize(week, ["start", "stop"]), "weekly", EVIDENCE)
    log = [
        write_local(a, b)
        for a, b in [(allstats, "endpoints"), (days, "days"), (week, "weeks")]
    ]
    dump(log, EVIDENCE / "summary_receipt.json")
    base = summary[
        (summary["mode"] == "standard")
        & (summary["sample"] == "pair")
        & summary.model.isin(
            ["season", "split", "gru", "anchor", "project_early", chosen()]
        )
    ]
    print(
        base.pivot(index=["panel", "model"], columns="endpoint", values="rmse")[
            ["D1", "D1-7", *PRIMARY]
        ]
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    run()
