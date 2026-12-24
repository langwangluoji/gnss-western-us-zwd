"""Do not let missing years or empty draws masquerade as zero errors."""

import numpy as np
import pandas as pd
from archive_design import YEARS, DOMAINS, SEED
from intervals import combine, intervals, signflip
from verification import save_table


def subset_years(obs, within):
    """Keep shared years and block draws without looking at gain signs or magnitudes."""
    a = np.asarray(obs)
    u = np.asarray(within)
    assert (
        a.ndim == 3
        and u.ndim == 4
        and u.shape[:2] == a.shape[:2]
        and u.shape[-1] == a.shape[-1]
    )
    assert a.shape[:2] == (len(DOMAINS), len(YEARS))
    ix = np.isfinite(a).all(axis=(0, 2))
    valid = np.isfinite(u).all(axis=(0, 3))
    n = int(valid[ix].sum(1).min()) if ix.any() else 0
    meta = pd.DataFrame(
        {
            "year": YEARS,
            "all_regions": ix.astype(int),
            "valid_draws": valid.sum(1),
            "total_draws": valid.shape[1],
            "common_years": ix.sum(),
            "used_draws": n,
        }
    )
    if ix.sum() < 6 or n < 0.9 * u.shape[2]:
        meta.used_draws = 0
        return meta, None, None
    d = np.stack([u[:, j][:, valid[j]][:, :n] for j in np.flatnonzero(ix)], axis=1)
    assert d.shape == (len(DOMAINS), int(ix.sum()), n, a.shape[-1])
    return meta, a[:, ix], d


def paired(obs, within, tests, root, label, family, regional=False):
    status, a, d = subset_years(obs, within)
    save_table(status, label + "_support", root)
    if a is None:
        print(label, "No common block interval, archived support only.", flush=True)
        return None
    years = status.year[status.all_regions == 1].to_list()
    results = []

    def report(p, u, keys, name, modes):
        samples = combine(p, u, seed=SEED + 90)
        for mode in modes:
            f = pd.DataFrame(keys, columns=["panel", "baseline", "model", "endpoint"])
            f["family"] = name
            f["mode"] = mode
            f["block"] = 90
            f["replicates"] = u.shape[1]
            f["years"] = len(years)
            f["all_years"] = int(len(years) == len(YEARS))
            for k, v in intervals(p, samples[mode]).items():
                f[k] = v
            f["flip_p"], f["flip_max_p"] = signflip(p)
            for j, y in enumerate(years):
                f[f"y{y}"] = p[j]
            results.append(f)

    report(
        a.mean(0),
        d.mean(0),
        [("equal", *k) for k in tests],
        family,
        ("combined", "years"),
    )
    if regional:
        report(
            np.concatenate(a, axis=1),
            np.concatenate(d, axis=2),
            [(r, *k) for r in DOMAINS for k in tests],
            family + "_regions",
            ("combined",),
        )
    return pd.concat(results, ignore_index=True)
