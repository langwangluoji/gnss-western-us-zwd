"""Stratified range and observation diagnostics for the matched station-pooling models."""

import numpy as np
import pandas as pd

from transfer_setup import YEARS, REGIONS, SEED
from transfer_scores import TestPanel, EVIDENCE, SHORTS
from casework import Frame
from intervals import REPS
from verification import ENDPOINTS, statistics, save_table, collapse
from radius import MASKS, algorithms
from refit import selection
from second_paths import HEADS, MESSAGES
from observations import frame
from season import xy
from scipy.spatial.distance import cdist


def mask_sets(p, local):
    q = p.case.query()
    r = frame(p.case.region, "reference")
    dist = cdist(xy(q), xy(r))
    nearest = np.argmin(dist, axis=1)
    np.testing.assert_allclose(dist.min(1), p.f["nominal_km"], atol=1.0e-5)
    dh = abs(r.height.values[nearest] - q.height.values)
    neff = np.exp(p.f["density"][..., 0])
    full = np.full((p.n, p.m), True)
    yield "all", full
    for tag, x, cut in [
        ("height_m", q.height.values, 500.0),
        ("height_difference_m", dh, 300.0),
        ("relief_m", q.rough.values, 100.0),
        ("coast_km", q.coast_km.values, 50.0),
        ("nominal_km", dist.min(1), 50.0),
        ("active_km", p.f["nearest_km"], 50.0),
        ("effective_stations", neff, 3.0),
        ("abs_departure", np.abs(local), 1.0),
    ]:
        for key, cond in [("lt", x < cut), ("ge", x >= cut)]:
            mask = full & np.isfinite(x) & cond
            if mask.any():
                yield f"{tag}_{key}_{int(cut)}", mask
    for tag, mo in [
        ("DJF", [1, 2, 12]),
        ("MAM", [3, 4, 5]),
        ("JJA", [6, 7, 8]),
        ("SON", [9, 10, 11]),
    ]:
        mask = full & p.dates.month.isin(mo)[:, None]
        if mask.any():
            yield tag, mask


def weekly(p, values):
    assert values.shape == (p.n, p.m, 7)
    x = []
    for a, b in [(0, 1), (1, 7), (0, 7)]:
        valid = p.valid[..., a:b]
        value = np.where(valid, values[..., a:b], 0.0).sum(
            -1, dtype=float
        ) / np.maximum(1, valid.sum(-1))
        x.append(value)
    return np.stack(x, -1)


def stats(p, data, tag, layout, names):
    ids = [ENDPOINTS.index(k) for k in SHORTS]
    y = p.yband[..., ids]
    keep = p.keep()[..., ids]
    out = []
    for case, mask in data:
        cutoff = keep & mask[..., None]
        if not cutoff.any():
            continue
        for j, name in enumerate(names):
            v = layout[j]
            a = collapse(statistics(v, y, cutoff))
            for k, endpoint in enumerate(SHORTS):
                if a["sites"][k]:
                    out.append(
                        dict(
                            panel=p.case.key,
                            year=p.year,
                            layout=tag,
                            group=case,
                            model=name,
                            endpoint=endpoint,
                            **{
                                f: a[f][k]
                                for f in (
                                    "sites",
                                    "records",
                                    "rmse",
                                    "mae",
                                    "bias",
                                    "mse",
                                )
                            },
                        )
                    )
    return out


def summaries(p):
    signals = []
    perf = []
    with np.load(p.case.path / "signals.npz") as archive:
        groups = list(mask_sets(p, archive["departure"]))
        assert list(archive["columns"]) == list(MESSAGES)
        for kind in HEADS:
            arr = archive[kind]
            for tag, mask in groups:
                # Site averages only over dates with at least one available local reference.
                valid = mask & np.isfinite(arr[:, :, 0, 0])
                eligible = valid.any(0)
                if not eligible.any():
                    continue
                den = valid.sum(0)[eligible]
                avg = (
                    np.where(valid[..., None, None], arr, 0.0).sum(0, dtype=float)[
                        eligible
                    ]
                    / den[:, None, None]
                )
                mean = avg.mean(0)
                for j, rng in enumerate([30, 75, 150, 300]):
                    signals.append(
                        dict(
                            panel=p.case.key,
                            year=p.year,
                            group=tag,
                            model=kind,
                            head=rng,
                            sites=int(eligible.sum()),
                            cases=int(valid.sum()),
                            **dict(zip(MESSAGES, mean[j])),
                        )
                    )
    names = algorithms(selection())
    with np.load(p.case.path / "radius.npz") as d:
        assert list(d["models"]) == names and list(d["masks"]) == list(MASKS)
        removed = d["dropped"]
        base = removed[0] & d["eligible"][None]
        affected = np.broadcast_to(base.any(1)[None], (p.n, p.m))
        sub = [("all", np.ones_like(affected)), ("affected", affected)]
        v = d["pred"]
        m0 = [weekly(p, p.pred(k)[..., :7]) for k in names]
        perf += stats(p, groups + [("affected", affected)], "unmasked", m0, names)
        for i, key in enumerate(MASKS):
            table = [weekly(p, v[i, :, :, j, :]) for j in range(len(names))]
            perf += stats(p, sub, key, table, names)
        desc = dict(
            panel=p.case.key,
            year=p.year,
            affected=int(affected[0].sum()),
            planned_removed=float(removed[0].sum(1).mean()),
            eligible_removed=float(base.sum(1).mean()),
            overlap=int((removed[0] & removed[1]).sum()),
            initial_km=float(np.median(p.f["eligible_km"])),
            gap_km=float(np.median(d["remaining"][0])),
            matched_km=float(np.median(d["remaining"][1])),
        )
    return signals, perf, desc


def contrasts(scores):
    rng = np.random.default_rng(SEED)
    annual = []
    out = []
    ix = rng.integers(len(YEARS), size=(REPS, len(YEARS)))
    for key, g in scores[scores.group.isin(["all", "affected"])].groupby(
        ["panel", "group", "endpoint"]
    ):
        t = g.pivot(index="year", columns=["model", "layout"], values="rmse").reindex(
            YEARS
        )
        assert np.isfinite(t.to_numpy()).all()

        def add(label, value):
            a = np.asarray(value)
            assert len(a) == len(YEARS)
            lo, hi = np.quantile(a[ix].mean(1), [0.025, 0.975])
            tag = dict(zip(["panel", "group", "endpoint"], key), contrast=label)
            out.append(
                dict(
                    **tag,
                    difference=a.mean(),
                    years_positive=int((a > 0).sum()),
                    lower=lo,
                    upper=hi,
                )
            )
            for year, metric in zip(YEARS, a):
                annual.append(dict(**tag, year=year, difference=metric))

        for name in algorithms(selection()):
            add("gap_minus_control_" + name, t[name, "local_gap"] - t[name, "control"])
            add(
                "gap_minus_unmasked_" + name, t[name, "local_gap"] - t[name, "unmasked"]
            )
        delta = {}
        for which in ("unmasked", *MASKS):
            delta[which] = t["near_fixed", which] - t["near_adaptive", which]
            add("fixed_minus_adaptive_" + which, delta[which])
        add("adaptive_gain_gap_minus_control", delta["local_gap"] - delta["control"])
    return pd.DataFrame(out), pd.DataFrame(annual)


def collapse_years(d, keys, cols):
    g = d.groupby(keys)
    z = g[cols].mean()
    z["year_count"] = g.year.nunique()
    z["site_years"] = g.sites.sum()
    target = "cases" if "cases" in d else "records"
    z[target] = g[target].sum()
    return z.reset_index()


def main():
    from embargo import require_release

    require_release()
    trends = []
    rows = []
    scenarios = []
    for reg in REGIONS:
        for y in YEARS:
            p = TestPanel(Frame(reg, "target", y))
            q, r, d = summaries(p)
            trends += q
            rows += r
            scenarios.append(d)
        print(reg, len(rows), flush=True)
    scores = pd.DataFrame(rows)
    t = collapse_years(
        pd.DataFrame(trends), ["panel", "model", "head", "group"], list(MESSAGES)
    )
    perf = collapse_years(
        scores,
        ["panel", "group", "layout", "model", "endpoint"],
        ["rmse", "mae", "bias", "mse"],
    )
    save_table(t, "attention", EVIDENCE)
    save_table(pd.DataFrame(scenarios), "radius_design", EVIDENCE)
    save_table(perf, "terrain_scores", EVIDENCE)
    result, annual = contrasts(scores)
    save_table(result, "radius_contrasts", EVIDENCE)
    save_table(annual, "radius_years", EVIDENCE)
    sample = result[(result.group == "affected") & (result.endpoint == "D1")]
    print(
        sample[
            sample.contrast.isin(
                [
                    "gap_minus_control_split",
                    "fixed_minus_adaptive_unmasked",
                    "fixed_minus_adaptive_local_gap",
                    "gap_minus_control_near_adaptive",
                ]
            )
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
