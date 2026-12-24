"""Separate calendar, recent-issue and long corrections on the same supported dates."""

import numpy as np
import pandas as pd
from transfer_setup import REGIONS, YEARS, SEED
from casework import Frame
from transfer_scores import TestPanel, chosen, EVIDENCE
from intervals import REPS
from verification import save_table, statistics, ENDPOINTS
from diagnostics import weighted, centered
from spec import PRIMARY, BANDS

GROUPS = {"week": (1, 7), "remainder": (8, 30), "late": (31, 90)}
POINTS = ("D1", "D1-7", "D8-30", "D8-90", *PRIMARY)


def decompose(truth, base, cycle, pred, keep, lo, hi):
    """C + sum D_k = total correction. Attribute each product with the total error sum."""
    sl = slice(lo - 1, hi)
    y = truth[..., sl]
    ok = np.isfinite(y)
    n = np.maximum(1, ok.sum(axis=-1))

    def value(x):
        return np.where(ok, x[..., sl], 0.0).sum(-1, dtype="f8") / n

    def mean(z):
        return weighted(z, keep)

    error = value(truth) - value(base)
    delta = value(pred) - value(base)
    parts = {"calendar": value(cycle) - value(base)}
    departure = np.where(ok, pred[..., sl].astype(float) - cycle[..., sl], 0.0)
    for label, (a, b) in GROUPS.items():
        first = max(lo, a)
        last = min(hi, b)
        parts[label] = (
            departure[..., first - lo : last - lo + 1].sum(-1, dtype="f8") / n
            if first <= last
            else np.zeros_like(error)
        )
    np.testing.assert_allclose(sum(parts.values()), delta, atol=1.0e-10, rtol=1.0e-12)
    effects = {k: mean(v * (2.0 * error - delta)) for k, v in parts.items()}
    gain = mean(error**2 - (error - delta) ** 2)
    np.testing.assert_allclose(sum(effects.values()), gain, atol=1.0e-8)
    return dict(
        terms=effects,
        other=dict(
            total=gain,
            cross=mean(2.0 * error * delta),
            cost=mean(delta**2),
            mse_base=mean(error**2),
            mse_model=mean((error - delta) ** 2),
            stations=int(keep.any(0).sum()),
            issues=int(keep.sum()),
        ),
    )


def corrections(p):
    rows = []
    for model, cycle in dict.fromkeys(
        [
            ("split", "season"),
            ("gru", "harmonic"),
            ("gru_history", "harmonic"),
            ("project_early", "anchor"),
            (chosen(), "anchor"),
            ("long_gru", "harmonic"),
        ]
    ):
        base = p.pred("season")
        c = p.pred(cycle)
        pred = p.pred(model)
        for name in ("D1-7", "D8-30", "D1-30", "D1-90", "D31-90"):
            j = ENDPOINTS.index(name)
            keep = p.keep()[..., j]
            if not keep.any():
                continue
            out = decompose(p.yday, base, c, pred, keep, *BANDS[name])
            rows.append(
                dict(
                    panel=p.case.key,
                    year=p.year,
                    baseline="season",
                    cycle=cycle,
                    model=model,
                    endpoint=name,
                    **out["terms"],
                    **out["other"],
                )
            )
    return rows


def matched(panels):
    out = []
    for p in panels:
        np.testing.assert_array_equal(p.names, panels[0].names)
    tests = list(
        dict.fromkeys(
            [
                ("season", "split"),
                ("season", "gru"),
                ("season", "gru_history"),
                ("gru_history", "gru"),
                ("season", chosen()),
                ("anchor", chosen()),
                ("anchor", "project_early"),
                ("project_early", chosen()),
                ("long_gru_recent", "long_gru"),
                ("long_gru_today", "long_gru"),
            ]
        )
    )
    for name in POINTS:
        a, b = BANDS[name]
        dates = [
            list(
                zip(
                    p.dates.strftime("%m%d"),
                    (p.dates + pd.Timedelta(days=b)).strftime("%m%d"),
                )
            )
            for p in panels
        ]
        lookup = sorted(set.union(*(set(t) for t in dates)))
        index = [np.array([lookup.index(k) for k in frame]) for frame in dates]
        shape = (len(panels), len(lookup), panels[0].m)
        y = np.zeros(shape, dtype="f8")
        valid = np.zeros(shape, dtype=bool)
        j = ENDPOINTS.index(name)
        for i, p in enumerate(panels):
            y[i, index[i]] = p.yband[..., j]
            valid[i, index[i]] = p.keep(mode="complete")[..., j]
        maps = {}
        for key in dict.fromkeys(k for pair in tests for k in pair):
            v = np.zeros_like(y)
            for i, p in enumerate(panels):
                v[i, index[i]] = p.pred(key)[..., a - 1 : b].mean(-1, dtype="f8")
            maps[key] = v
        for base, model in tests:
            v = centered(
                y - maps[base], maps[model] - maps[base], valid.copy(), min_events=2
            )
            if v is not None:
                out.append(
                    dict(panel=p.case.key, endpoint=name, base=base, model=model, **v)
                )
    return out


def aligned(p):
    """Calendar-end matched support and every phase of nonoverlapping target verification."""
    data = []
    labels = list(dict.fromkeys(["season", "gru", "split", "anchor", chosen()]))
    tables = {k: p.band(p.pred(k)) for k in labels}
    for tag in ("D1-30", "D1-90", "D31-90"):
        j = ENDPOINTS.index(tag)
        lo, hi = BANDS[tag]
        n = hi - lo + 1
        ok = p.keep()[..., j]
        obs = p.yband[..., j]
        for offset in range(n):
            valid = ok[offset::n]
            if not valid.any():
                continue
            means = {}
            for model in labels:
                err = tables[model][offset::n, ..., j] - obs[offset::n]
                mse = np.where(valid, err**2, 0.0).sum(0) / np.maximum(1, valid.sum(0))
                means[model] = float(np.sqrt(mse[valid.any(0)]).mean())
            data.append(
                dict(
                    panel=p.case.key,
                    year=p.year,
                    endpoint=tag,
                    offset=offset,
                    days=n,
                    sites=int(valid.any(0).sum()),
                    windows=int(valid.sum()),
                    **means,
                )
            )
    return data


def spatial_check(panels):
    q = panels[0].case.query()
    xy = np.floor(q[["lat", "lon"]].values)
    cells, assign = np.unique(xy, axis=0, return_inverse=True)
    m = len(cells)
    rng = np.random.default_rng(SEED + 120)
    weights = rng.multinomial(m, np.full(m, 1.0 / m), size=REPS)[:, assign]
    out = []
    for name in ["D31-90", "D1-30", "D1-90"]:
        j = ENDPOINTS.index(name)
        for base, model in [
            ("season", "gru"),
            ("season", "split"),
            ("anchor", chosen()),
        ]:
            gains = []
            for p in panels:
                t = p.yband[..., j : j + 1]
                keep = p.keep()[..., j : j + 1]
                score = []
                for k in [base, model]:
                    v = p.band(p.pred(k))[..., j : j + 1]
                    score.append(statistics(v, t, keep)[:, 0, 1])
                gains.append(score[0] - score[1])
            g = np.stack(gains)
            den = weights @ np.isfinite(g).astype("f8").T
            replicas = (weights @ np.nan_to_num(g).T) / np.maximum(1, den)
            replicas = replicas[(den > 0).all(1)].mean(1)
            left, right = np.quantile(replicas, [0.025, 0.975])
            out.append(
                dict(
                    panel=panels[0].case.key,
                    endpoint=name,
                    base=base,
                    model=model,
                    cells=m,
                    reps=len(replicas),
                    gain=np.nanmean(g, axis=1).mean(),
                    lower=left,
                    upper=right,
                )
            )
    return out


def main():
    from embargo import require_release

    require_release()
    rows = []
    controlled = []
    nonoverlap = []
    spatial = []
    for reg in REGIONS:
        panels = [TestPanel(Frame(reg, "target", y)) for y in YEARS]
        for p in panels:
            rows.extend(corrections(p))
            nonoverlap += aligned(p)
        controlled += matched(panels)
        spatial += spatial_check(panels)
        print(reg, len(rows), len(controlled), flush=True)
    effects = pd.DataFrame(rows)
    save_table(effects, "correction_years", EVIDENCE)
    grouped = (
        effects.drop(columns=["year", "stations", "issues"])
        .groupby(["panel", "baseline", "cycle", "model", "endpoint"])
        .mean()
        .reset_index()
    )
    save_table(grouped, "corrections", EVIDENCE)
    save_table(pd.DataFrame(controlled), "calendar_effects", EVIDENCE)
    save_table(pd.DataFrame(spatial), "spatial_sensitivity", EVIDENCE)
    data = pd.DataFrame(nonoverlap)
    byphase = (
        data.drop(columns=["year", "sites", "windows"])
        .groupby(["panel", "endpoint", "days", "offset"])
        .mean()
        .reset_index()
    )
    save_table(byphase, "nonoverlap", EVIDENCE)
    report = []
    for (label, endpoint), v in byphase.groupby(["panel", "endpoint"]):
        for a, b in [("season", "gru"), ("season", "split"), ("anchor", chosen())]:
            gain = v[a] - v[b]
            report.append(
                dict(
                    panel=label,
                    endpoint=endpoint,
                    baseline=a,
                    model=b,
                    mean=gain.mean(),
                    median=gain.median(),
                    minimum=gain.min(),
                    maximum=gain.max(),
                    wins=(gain > 0).sum(),
                    phases=len(v),
                )
            )
    save_table(pd.DataFrame(report), "nonoverlap_summary", EVIDENCE)
    print(grouped[grouped.endpoint == "D1-90"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
