"""Matched-marginal uncertainty comparisons for fresh NGL transfer locations."""

import argparse
import time

import numpy as np
import pandas as pd
import torch

from transfer_setup import YEARS, REGIONS, SEED
from casework import Frame
from transfer_scores import TestPanel, chosen, EVIDENCE
from intervals import blocks, combine, intervals
from temporal_law import load
from verification import ENDPOINTS, save_table
from probability import values
from compare import windows
from spec import BANDS, PRIMARY
from resampling import station_stat
from validate_dependence import measure, averaged, EPS

PAIRS = [("shuffled", "historical"), ("ar", "floor")]
DIRECT = ("D1", "D1-7", *PRIMARY)
FIELDS = ("crps", "cover50", "width50", "is50", "cover90", "width90", "is90")
CONTRAST = "D1-90_crps"


def paired_scores(y, mu, scale, law, method):
    pieces = []
    cols = []
    for key in DIRECT:
        lo, hi = BANDS[key]

        def av(x):
            return x[:, lo - 1 : hi].mean(1, dtype="f8")

        v = values(law, key, av(mu), av(scale), av(y), "empirical")
        for k in FIELDS:
            pieces.append(v[k])
            cols.append((method, key, k))
    return np.column_stack(pieces), cols


def panel_score(p, grid, ranks, device):
    complete = p.keep(mode="complete")[..., ENDPOINTS.index("D1-90")]
    assert complete.any()
    scale = windows(p.scale)[complete]
    obs = p.yday[complete]
    mu = p.pred(chosen())[complete]
    assert np.isfinite(obs).all() and np.isfinite(mu).all() and np.isfinite(scale).all()
    common = dict(
        panel=p.case.key,
        year=p.year,
        paths=int(complete.sum()),
        sites=int(complete.any(0).sum()),
    )
    result = measure(
        mu, scale, obs, ranks, grid["projection"], device=device, batch=128
    )
    rows = []
    raw = []
    names = sorted({k.partition("_")[0] for k in result})
    assert names == ["ar", "floor", "historical", "shared", "shuffled"]
    mats = {}
    for name in names:
        ensemble = [k for k in result if k.partition("_")[0] == name]
        mats[name] = np.mean([result[k] for k in ensemble], axis=0)
        for k in ensemble:
            summary = averaged(result[k], complete)
            raw.append(
                dict(
                    **common,
                    template=name,
                    seed=int(k.partition("_")[2] or 0),
                    **dict(zip(EPS, summary)),
                )
            )
        rows.append(
            dict(
                **common,
                template=name,
                **dict(zip(EPS, averaged(mats[name], complete))),
            )
        )
    direct = []
    for label, model in [("anchor", "anchor"), ("projection", chosen())]:
        values_, cols = paired_scores(
            obs, p.pred(model)[complete], scale, grid[label], label
        )
        record = dict(zip(cols, averaged(values_, complete)))
        for endpoint in DIRECT:
            direct.append(
                dict(
                    **common,
                    law=label,
                    model=model,
                    endpoint=endpoint,
                    **{k: record[(label, endpoint, k)] for k in FIELDS},
                )
            )
    ix = EPS.index(CONTRAST)
    diff = np.column_stack(
        [mats[base][:, ix] - mats[alt][:, ix] for base, alt in PAIRS]
    )
    point = averaged(diff, complete)
    full = np.zeros((*complete.shape, len(PAIRS)), dtype="f8")
    full[complete] = diff
    valid = np.broadcast_to(complete[..., None], full.shape)
    draws = station_stat(full, valid, blocks(p.year, p.n), root=False)
    return rows, raw, direct, point, draws


def summary(d, by, fields):
    g = d.groupby(by)
    out = g[list(fields)].mean()
    out["years"] = g.year.nunique()
    out["site_years"] = g.sites.sum()
    out["paths"] = g.paths.sum()
    return out.reset_index()


def main(device):
    from embargo import require_release

    require_release()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    grid, ranks = load()
    rows = []
    raw = []
    direct = []
    points = []
    sims = []
    keys = []
    t = time.monotonic()
    for region in REGIONS:
        per = []
        within = []
        for yr in YEARS:
            p = TestPanel(Frame(region, "target", yr))
            z, v, u, a, b = panel_score(p, grid, ranks, device)
            rows.extend(z)
            raw.extend(v)
            direct.extend(u)
            per.append(a)
            within.append(b)
            print(region, yr, z[0]["paths"], round(time.monotonic() - t, 1), flush=True)
        annual = np.stack(per)
        points.append(annual)
        sims.append(combine(annual, np.stack(within), SEED + 90)["combined"])
        keys.extend([(region + "_target", a, b) for a, b in PAIRS])
    q = intervals(np.concatenate(points, axis=1), np.concatenate(sims, axis=1))
    z = pd.DataFrame(keys, columns=["panel", "baseline", "method"])
    for k, v in q.items():
        z[k] = v
    z["metric"] = CONTRAST
    save_table(z, "law_contrasts", EVIDENCE)
    full = pd.DataFrame(rows)
    direct = pd.DataFrame(direct)
    save_table(full, "path_years", EVIDENCE)
    save_table(pd.DataFrame(raw), "path_seeds", EVIDENCE)
    save_table(direct, "law_years", EVIDENCE)
    out = summary(full, ["panel", "template"], EPS)
    save_table(out, "path_distribution", EVIDENCE)
    save_table(
        summary(direct, ["panel", "law", "model", "endpoint"], FIELDS),
        "law_windows",
        EVIDENCE,
    )
    print(
        out[
            [
                "panel",
                "template",
                CONTRAST,
                "D1-90_cover90",
                "D1-90_width90",
                "energy",
                "variogram",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print(z.round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    a = p.parse_args()
    main(a.device)
