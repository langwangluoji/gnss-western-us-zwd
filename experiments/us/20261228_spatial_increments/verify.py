"""Verify all public tables and optionally check individual near pairs locally."""
import argparse
from itertools import combinations

import numpy as np
import pandas as pd

from analyze import FITS, HERE, METRICS, MODELS, PANELS, SOURCE, load_inputs, published_agreement

KEY = ["band", "panel", "lead", "model"]
SUPPORT = ["pairs", "records", "sites", "pair_months"]


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=2e-10, atol=2e-10)


def check_tables():
    fit = pd.read_csv(HERE / "fits.csv")
    score = pd.read_csv(HERE / "scores.csv")
    ci = pd.read_csv(HERE / "intervals.csv")
    assert len(fit) == 320 and len(score) == 192 and len(ci) == 3744
    assert not fit.duplicated(KEY + ["seed"]).any()
    assert not ci.duplicated(["band", "panel", "lead", "comparison", "metric"]).any()
    assert set(zip(fit.model, fit.seed)) == set(FITS)
    assert (fit.groupby(KEY[:3])[SUPPORT + ["observed_gamma"]].nunique() == 1).all().all()
    assert (fit.groupby(KEY[:3]).size() == 5).all()
    close(fit.predicted_gamma / fit.observed_gamma, fit.semivariance_ratio)
    close(fit.amplitude**2, fit.semivariance_ratio)
    close(fit.one_minus_rho2, 1 - fit.rho**2)
    close(fit.amplitude_term, (fit.amplitude - fit.rho)**2)
    close(fit.normalized_mse, fit.rmse_mm**2 / (2 * fit.observed_gamma))
    close(fit.normalized_mse, fit.one_minus_rho2 + fit.amplitude_term)
    columns = SUPPORT + list(METRICS)
    close(fit.groupby(KEY)[columns].mean().sort_index().to_numpy(),
          score.set_index(KEY).sort_index()[columns].to_numpy())
    close(score.normalized_mse, score.one_minus_rho2 + score.amplitude_term)
    published_agreement(score.to_dict("records"))
    raw_fits = pd.read_csv(SOURCE / "evidence/increments_seed.csv")
    raw_fits = raw_fits[(raw_fits.design == "space") & (raw_fits.center == "raw")]
    link = fit[fit.panel == "raw"].merge(raw_fits, left_on=["model", "seed", "band", "lead"],
                                        right_on=["model", "seed", "band", "h"], validate="one_to_one")
    assert len(link) == 64
    close(link.rmse_mm, link.increment_rmse)
    close(link.rho, link.cosine)
    for _, section in score.groupby(["band", "model"]):
        group = section.set_index(["panel", "lead"])
        for h in (0,6):
            close(group.loc[("matched_raw",h), SUPPORT].astype(float),
                  group.loc[("pair_month",h), SUPPORT].astype(float))
        for name in ("pairs", "sites", "records"):
            assert group.at[("common_leads",0), name] == group.at[("common_leads",6), name]
    lookup = score.set_index(KEY).to_dict("index")
    assert np.isfinite(ci[["estimate", "lo", "hi"]]).all().all() and (ci.lo <= ci.hi).all()
    for row in ci.itertuples():
        def value(h, model):
            return lookup[row.band, row.panel, h, model][row.metric]
        if row.lead == "6-0":
            reference = value(6, row.comparison) - value(0, row.comparison)
        else:
            comps = row.comparison.split("-")
            reference = value(int(row.lead), comps[0])
            if len(comps) == 2:
                reference -= value(int(row.lead), comps[1])
        assert abs(row.estimate - reference) < 2e-8
    print("Public checks passed for 320 fits, 192 scores and 3744 interval estimates.")
    return fit, ci


def check_archive(fit, ci):
    # Independent enumeration of the closest pairs, using pandas groups and
    # Pearson correlation on the resulting individual rows.
    ts, xy, values = load_inputs()
    lookup = fit[fit.band == "km0_25"].set_index(["panel", "lead", "model", "seed"])
    days = (ts // 24 - ts[0] // 24) // 14
    assert np.array_equal(np.unique(days), np.arange(48))
    counts = np.random.default_rng(25122026).multinomial(48, np.ones(48)/48, size=4096)
    for h in (0, 6):
        pieces = []
        for i, j in combinations(range(len(xy)), 2):
            if np.linalg.norm(xy[i] - xy[j]) > .025:
                continue
            delta = values[:, i] - values[:, j]
            jointly = np.isfinite(delta[:, :, 0]).all(1)
            data = pd.DataFrame(delta[:, h//6, :]).assign(pair=150*i+j, block=days,
                month=(ts+h).astype("datetime64[h]").astype("datetime64[M]"), both=jointly)
            pieces.append(data.dropna(subset=[0]))
        raw = pd.concat(pieces, ignore_index=True)
        observed = raw.groupby(["pair", "month"])[0].transform("size")
        matched = raw[observed >= 6]
        centered = matched.copy()
        cols = list(range(6))
        centered[cols] -= matched.groupby(["pair", "month"])[cols].transform("mean")
        for name, df in zip(PANELS, [raw, matched, centered, raw[raw.both]]):
            actual = df[0].to_numpy()
            per_fit = []
            for col, (model, seed) in enumerate(FITS, 1):
                row = lookup.loc[(name, h, model, seed)]
                assert row.records == len(df) and row.pairs == df.pair.nunique()
                assert row.pair_months == df.groupby(["pair","month"]).ngroups
                p = df[col].to_numpy()
                sse = (actual-p)**2
                close(row.rmse_mm, np.sqrt(np.mean(sse)))
                close(row.semivariance_ratio, np.mean(p*p) / np.mean(actual*actual))
                if name == "pair_month":
                    close(row.rho, np.corrcoef(actual, p)[0,1])
                else:
                    close(row.rho, np.sum(p*actual) / np.linalg.norm(p) / np.linalg.norm(actual))
                numerator = np.bincount(df.block, sse, minlength=48)
                denominator = np.bincount(df.block, minlength=48)
                per_fit.append(np.sqrt((counts @ numerator) / (counts @ denominator)))
            errors = {m: np.mean([per_fit[j] for j in js], axis=0) for m, js in MODELS.items()}
            errors.update({"111-"+m: errors["111"]-errors[m] for m in ("attention", "kriging")})
            for method, draws in errors.items():
                interval = ci[(ci.band=="km0_25") & (ci.panel==name) & (ci.lead==str(h))
                              & (ci.comparison==method) & (ci.metric=="rmse_mm")]
                close(np.percentile(draws, [2.5,97.5]), interval[["lo","hi"]].to_numpy()[0])
    print("Local direct checks passed for 40 near-pair fits and 40 RMSE intervals.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so checks remain active")
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", action="store_true")
    args = parser.parse_args()
    fit, ci = check_tables()
    if args.archive:
        check_archive(fit, ci)
