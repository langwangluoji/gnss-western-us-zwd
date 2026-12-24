"""Evaluate the supplementary multiplier, its fixed controls and site memory."""

import argparse
import numpy as np
import pandas as pd
from transfer_setup import REGIONS, YEARS, SEED
from casework import frames, Frame, record
from adjusted import names, decision
from transfer_scores import TestPanel, SHORTS, EVIDENCE, chosen, summarize
from transfer_ci import sample, combine, tabulate
from verification import ENDPOINTS, collapse, statistics, save_table
from spec import PRIMARY
from weather_diagnostics import decompose


class TimePanel(TestPanel):
    def pred(self, name):
        if not name.startswith(("tail_", "time_")):
            return super().pred(name)
        a = self.case.read(name)
        if a.shape[-1] == 7:
            y = self.case.read("season").copy()
            y[..., :7] = a
            return y
        return a


def scores(p, retained):
    tags = record(p.case, "timing")["methods"]
    assert set(retained) <= set(tags)
    np.testing.assert_allclose(
        p.pred("time_raw"), p.pred(chosen()), rtol=0.0, atol=1.0e-4
    )
    rows = []
    effect = []
    for name in [*tags, "season", "gru", "split", chosen()]:
        pred = p.pred(name)
        z = statistics(p.band(pred), p.yband, p.keep())
        rows.append(
            pd.DataFrame(
                dict(
                    panel=p.case.key,
                    year=p.year,
                    sample=p.sample,
                    mode="standard",
                    model=name,
                    endpoint=ENDPOINTS,
                    **collapse(z),
                )
            )
        )
        if name == retained[1]:
            base = p.pred("season")
            for key, n in [("D1-30", 30), ("D1-90", 90)]:
                keep = p.keep()[..., ENDPOINTS.index(key)]
                if keep.any():
                    out = decompose(p.yday, base, base, pred, keep, 1, n)
                    effect.append(
                        dict(
                            panel=p.case.key,
                            year=p.year,
                            model=name,
                            endpoint=key,
                            **out["terms"],
                            **out["other"],
                        )
                    )
    return pd.concat(rows, ignore_index=True), effect


def contrasts(retained):
    first, last = retained
    near = [
        (baseline, first, tag)
        for baseline in ("time_raw", "time_lead", "time_cut3")
        for tag in [*SHORTS, "D1-30", "D1-90"]
    ]
    tail = [
        (first, b, t)
        for b in [
            "tail_full",
            "tail_reliable",
            "tail_cautious",
            "tail_local",
            "tail_broad",
            "tail_attenuate",
        ]
        for t in PRIMARY
    ]
    summary = [
        (a, last, t) for a in ("season", "split", "gru") for t in [*SHORTS, *PRIMARY]
    ]
    return {"week_gain": near, "local_memory": tail, "supplement": summary}


def gains(c):
    info = c.info()
    dates = pd.DatetimeIndex(
        pd.Timestamp("2000-01-01") + pd.to_timedelta(c.orig, unit="D")
    )
    masks = {"all": np.ones(len(dates), bool)}
    for name, mo in [
        ("DJF", [12, 1, 2]),
        ("MAM", [3, 4, 5]),
        ("JJA", [6, 7, 8]),
        ("SON", [9, 10, 11]),
    ]:
        masks[name] = dates.month.isin(mo)
    out = []
    with np.load(c.path / "gains.npz") as d:
        assert d["rho"].shape == (len(info["names"]), 7)
        for method in ["lead", "lag", "context"]:
            w = d["w_" + method]
            for label, keep in masks.items():
                if not keep.any():
                    continue
                for h in range(7):
                    v = w[keep, :, h].astype(float)
                    out.append(
                        dict(
                            panel=c.key,
                            year=c.year,
                            method=method,
                            season=label,
                            lead=h + 1,
                            mean=v.mean(),
                            sd=v.std(),
                            q05=np.quantile(v, 0.05),
                            q95=np.quantile(v, 0.95),
                            correlation=d["rho"][:, h].mean(),
                            fraction_zero=(v == 0.0).mean(),
                        )
                    )
    return out


def main(device):
    from embargo import require_release

    require_release()
    keep = names(decision())
    allrows = []
    estimate = []
    weights = []
    contributions = []
    for reg in REGIONS:
        panels = [TimePanel(Frame(reg, "target", year)) for year in YEARS]
        for p in panels:
            z, d = scores(p, keep)
            allrows.append(z)
            contributions += d
            weights += gains(p.case)
        for tag, options in contrasts(keep).items():
            vals, mock = zip(*(sample(p, options, device, 90) for p in panels))
            obs = np.stack(vals)
            b = combine(obs, np.stack(mock), SEED + 90)
            keys = [(reg + "_target", *o) for o in options]
            estimate += tabulate(obs, b, keys, tag, 90, ["combined", "years"])
        print(reg, flush=True)
    for c in frames(roles=["sonde"]):
        p = TimePanel(c)
        z, d = scores(p, keep)
        allrows.append(z)
        contributions += d
        weights += gains(c)
    z = pd.concat(allrows)
    result = summarize(z, ["endpoint"])
    cols = [
        "panel",
        "year",
        "endpoint",
        "model",
        "sites",
        "records",
        "rmse",
        "mae",
        "bias",
    ]
    save_table(
        z[z.model.isin([keep[1], "time_raw", "time_lead", "time_cut3"])][cols],
        "time_years",
        EVIDENCE,
    )
    save_table(result, "time_scores", EVIDENCE)
    save_table(pd.concat(estimate), "time_intervals", EVIDENCE)
    save_table(pd.DataFrame(contributions), "time_components", EVIDENCE)
    groups = ["panel", "method", "season", "lead"]
    weights = (
        pd.DataFrame(weights).drop(columns="year").groupby(groups).mean().reset_index()
    )
    save_table(weights, "time_gains", EVIDENCE)
    print(
        result[
            result.model.isin(
                [keep[1], "time_raw", "season", "split", "time_lead", "time_cut3"]
            )
        ]
        .pivot(index=["panel", "model"], columns="endpoint", values="rmse")[
            [*SHORTS, *PRIMARY]
        ]
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    main(a.parse_args().device)
