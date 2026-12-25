"""Horizontal contrasts and their 24-hour changes over sounding locations.

The balloon data supply evaluation only. No model is trained or calibrated.
Run from the repository root after vertical_issue and column_cross.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from domain import HERE, H, read, digest, table, dump, utc
from vertical_issue import LOCAL, OLD, LAYOUTS
from vertical_score import observations, predicted, METHODS, LEVELS
from resampling import DRAWS, multiplicities, ratio, stats

PLAN = HERE / "sounding_contrast_plan.json"
PAIRS = (
    ("111", "kriging"),
    ("continued", "kriging"),
    ("111", "110"),
    ("column_adaptive", "column_fixed"),
)
LEVEL = LEVELS.index(500)
DISTANCE = ("all", "to500", "500to1000", "over1000")


def local_totals():
    """All local profiles for which the earlier paired comparison was possible."""
    hashes = read(OLD / "provenance.json")["sha256"]

    def checked(p):
        assert digest(p) == hashes[p.relative_to(Path.cwd()).as_posix()]
        return p

    a = pd.read_csv(checked(LOCAL / "profiles.csv"), parse_dates=["time"])
    codes = pd.read_csv(checked(LOCAL / "sites.csv")).site
    sites = pd.Index(codes).get_indexer(a.site)
    assert sites.min() >= 0
    times = a.hour.values[:, None] - np.arange(7)
    common = np.ones(len(a), bool)
    for tag in LAYOUTS:
        with np.load(checked(LOCAL / f"kriging_{tag}.npz")) as pkt:
            i = np.searchsorted(pkt["times"], times)
            np.testing.assert_array_equal(pkt["times"][i], times)
            common &= np.isfinite(pkt["p"][i, sites[:, None]]).all(1)
    df = a.loc[common, ["site", "time", "hour", "local"]].rename(
        columns={"site": "station", "time": "nominal", "local": "local_ground"}
    )
    assert len(df) == 5878
    return df.sort_values(["hour", "station"]).reset_index(drop=True)


def cohort(period, source, resolved):
    initial = period == "2019"
    supplied = source == "local"
    assert initial or not supplied
    all_local = supplied and not resolved
    raw = (
        local_totals()
        if all_local
        else observations(period, "nominal" if initial else "release")
    )
    pred, d = predicted(raw, period, METHODS)
    assert len(d) == (5878 if all_local else 5481 if initial else 39438)
    d = d.copy()
    d["cycle"] = (
        pd.to_datetime(d["nominal"]).to_numpy(dtype="datetime64[h]").astype(np.int64)
    )
    if initial:
        d["minute"] = 0
    else:
        d["minute"] = d.release.dt.minute
        assert ((d.release.dt.hour.values == d.hour.values % 24)).all()
    total = d["local_ground" if supplied else "integral"].to_numpy()
    assert np.isfinite(total).all()
    if initial:
        earlier = pd.read_csv(OLD / "scores.csv", dtype={"h": str})
        name = "paired" if all_local else "local_qc" if supplied else "igra"
        reference = (
            earlier[(earlier["sample"] == name) & (earlier.h == "0")]
            .set_index("arm")
            .macro
        )
        maps = {"111": "joint", "continued": "control", "kriging": "kriging"}
    else:
        earlier = pd.read_csv(HERE / "column_total_scores.csv")
        reference = earlier[earlier.period == period].set_index("name").estimate
        maps = {k: k for k in METHODS}
    errors = {}
    for tag, old in maps.items():
        values = (pred[tag][:, :, 0] - total) ** 2
        pooled = pd.DataFrame(values.T).groupby(d.station).mean()
        errors[tag] = float(np.sqrt(pooled.to_numpy()).mean() - reference[old])
        assert abs(errors[tag]) < (0.005 if initial else 1e-9)
    keep = np.ones(len(d), bool)
    if resolved:
        keep = d.gap500.to_numpy() <= 500
        if initial:
            keep &= d.localgap500.to_numpy() <= 500
        assert keep.sum() == (4190 if initial else 33974)
    truth = {"whole": total[keep]}
    estimates = {"whole": {k: v[:, keep, 0] for k, v in pred.items()}}
    if resolved:
        truth["lower"] = d["local500" if supplied else "igra500"].to_numpy()[keep]
        assert np.isfinite(truth["lower"]).all()
        truth["upper"] = truth["whole"] - truth["lower"]
        estimates["upper"] = {k: v[:, keep, LEVEL] for k, v in pred.items()}
        estimates["lower"] = {
            k: estimates["whole"][k] - estimates["upper"][k] for k in METHODS
        }
    return d[keep].reset_index(drop=True), truth, estimates, errors


def matched(hour, cycle, site, minute, fallback, strict=False):
    """Launch pairs within one hour, joined to their exact successors."""
    df = pd.DataFrame(
        dict(hour=hour, cycle=cycle, site=site, minute=minute, flag=fallback)
    )
    if df.duplicated(["hour", "site"]).any():
        raise ValueError("Duplicate launch for an hour and station")
    df["row"] = np.arange(len(df))
    pairs = df.merge(df, on=["hour", "cycle"], suffixes=("0", "1"))
    active = pairs.site0 < pairs.site1
    if strict:
        active &= (
            (abs(pairs.minute0 - pairs.minute1) <= 15)
            & (pairs.flag0 == 0)
            & (pairs.flag1 == 0)
        )
    p = pairs.loc[active, ["hour", "cycle", "site0", "site1", "row0", "row1"]].copy()
    p.sort_values(["hour", "site0", "site1"], inplace=True, ignore_index=True)
    z = p.copy()
    z[["hour", "cycle"]] -= 24
    u = p.merge(
        z,
        on=["hour", "cycle", "site0", "site1"],
        suffixes=("", "next"),
        validate="one_to_one",
    )
    return p, u


def contrasts(index, values):
    def take(suffix):
        return (
            values[..., index["row0" + suffix].values]
            - values[..., index["row1" + suffix].values]
        )

    x = take("")
    return take("next") - x if "row0next" in index else x


def metrics(y, x):
    e = y - x
    energy = np.mean(y * y)
    pred = (x * x).mean(1)
    mse = (e * e).mean(1)
    product = (x * e).mean(1)
    np.testing.assert_allclose(pred + mse + 2 * product, energy, atol=1e-10, rtol=1e-12)
    return dict(
        rmse=np.sqrt(mse).mean(),
        obs_half=energy / 2,
        mean_half=pred.mean() / 2,
        error_half=mse.mean() / 2,
        product=product.mean(),
        cosine=np.mean((x * y).mean(1) / np.sqrt(pred * energy)),
    )


class PairWeights:
    """Every occurrence of the same station receives the same multiplier."""

    def __init__(self, pairs, year, draws=DRAWS):
        a, pair = np.unique(
            pairs[["site0", "site1"]].to_numpy(int), axis=0, return_inverse=True
        )
        self.members = a
        self.pair = pair.ravel()
        sites, j = np.unique(a, return_inverse=True)
        self.sites = sites
        ids = j.reshape(-1, 2)
        t = (pairs.hour.to_numpy() - utc(f"{year}-01-01")) // 336
        assert t.min() >= 0
        self.time = t
        self.n = len(sites)
        self.shape = (int(t.max() + 1), len(a))
        self.ids = t * len(a) + self.pair
        self.B = multiplicities(
            self.shape[0], draws, np.random.default_rng(41700 + year)
        )
        w = multiplicities(self.n, draws, np.random.default_rng(51800 + year))
        self.node = w
        self.edge = w[:, ids[:, 0]] * w[:, ids[:, 1]]
        self.remove = (~(a[None] == sites[:, None, None]).any(axis=2)).astype(float)
        self.count = self.sum(np.ones(len(t)))
        self.eligible = self.count.sum(0) >= 30
        self.w = self.B @ self.count
        assert self.eligible.any()
        assert np.all(self.remove @ self.count.sum(0) > 0)

    def sum(self, v):
        return np.bincount(
            self.ids, weights=v, minlength=int(np.prod(self.shape))
        ).reshape(self.shape)

    def score(self, error):
        """Per-model RMSE averaged after each resampling calculation."""
        nfit = len(error)
        mass = np.stack([self.sum(e * e) for e in error], axis=2)
        k, p = self.shape
        res = (self.B @ mass.reshape(k, p * nfit)).reshape(len(self.B), p, nfit)
        temporal = ratio(res.sum(1), self.w.sum(1, keepdims=True))
        crossed = ratio(
            np.einsum("dpf,dp->df", res, self.edge),
            (self.w * self.edge).sum(1, keepdims=True),
        )
        total = mass.sum(0)
        count = self.count.sum(0)
        jack = (self.remove @ total) / (self.remove @ count)[:, None]
        pair = total / count[:, None]
        a, b, c, d = [np.sqrt(v).mean(1) for v in (temporal, crossed, jack, pair)]
        np.testing.assert_allclose(a[0], b[0], atol=1e-11)
        np.testing.assert_allclose(
            a[0], np.sqrt(np.mean(error**2, axis=1)).mean(), atol=1e-11
        )
        return a, b, c, d[self.eligible]


def comparisons(errors, sampler):
    b = {k: sampler.score(v) for k, v in errors.items()}
    for left, right in PAIRS:
        b[left + "-" + right] = tuple(a - c for a, c in zip(b[left], b[right]))
    ci = stats({k: x[1] for k, x in b.items()})
    fixed = stats({k: x[0] for k, x in b.items()})
    ci[["time_lo", "time_hi"]] = fixed[["lo", "hi"]].to_numpy()
    ci["omit_min"] = [x[2].min() for x in b.values()]
    ci["omit_max"] = [x[2].max() for x in b.values()]
    ci["equal_pairs"] = [x[3].mean() for x in b.values()]
    ci["median_pair"] = [np.median(x[3]) for x in b.values()]
    ci["pair_q25"] = [np.quantile(x[3], 0.25) for x in b.values()]
    ci["pair_q75"] = [np.quantile(x[3], 0.75) for x in b.values()]
    ci["n_pairs_30"] = int(sampler.eligible.sum())
    ci["negative"] = [int((x[3] < 0).sum()) for x in b.values()]
    return ci


def decompose(errors):
    terms = []
    for k in METHODS:
        a, b = errors["lower"][k], errors["upper"][k]
        y = errors["whole"][k]
        np.testing.assert_allclose(a + b, y, atol=1e-10, rtol=1e-11)
        full, lo, hi, cov = [np.mean(v) for v in (y * y, a * a, b * b, 2 * a * b)]
        np.testing.assert_allclose(lo + hi + cov, full, atol=2e-11, rtol=1e-12)
        terms.append(dict(model=k, total=full, lower=lo, upper=hi, twice_product=cov))
    return terms


def main():
    scores, ci, parts, provenance = [], [], [], []
    for period, source in (("2019", "local"), ("2019", "igra"), ("2022-25", "igra")):
        for layer in (False, True):
            df, y, p, checks = cohort(period, source, layer)
            base = dict(
                period=period, source=source, support="resolved" if layer else "all"
            )
            provenance.append(dict(**base, launches=len(df), prior_gaps_mm=checks))
            print(base, len(df), flush=True)
            sites, ids = np.unique(df.station.values, return_inverse=True)
            pos = (
                pd.read_csv(H / "sonde_sites.csv")
                .set_index("station")
                .loc[sites, ["x", "y"]]
                .to_numpy()
            )
            km = cdist(pos, pos) / 1000
            old = period == "2019"
            fallback = df.fallback.fillna(1) if "fallback" in df else np.ones(len(df))
            for strict in ((False,) if old else (False, True)):
                today, day = matched(
                    df.hour, df.cycle, ids.ravel(), df.minute, fallback, strict
                )
                for change, index in ((False, today), (True, day)):
                    raw = km[index.site0, index.site1]
                    assert raw.min() > 0
                    sampler = PairWeights(index, int(period[:4]))
                    cols = dict(
                        **base,
                        screen="strict" if strict else "all",
                        change_hours=24 if change else 0,
                    )
                    err = {}
                    for target in y:
                        fields = dict(**cols, target=target)
                        z = contrasts(index, y[target])
                        v = {k: contrasts(index, a) for k, a in p[target].items()}
                        err[target] = {k: t - z for k, t in v.items()}
                        conf = comparisons(err[target], sampler)
                        ci.append(
                            conf.assign(
                                **fields,
                                n=len(index),
                                pairs=len(sampler.members),
                                sites=sampler.n,
                            )
                        )
                        for band, mask in zip(
                            DISTANCE,
                            (
                                np.ones(len(index), bool),
                                raw <= 500,
                                (raw > 500) & (raw <= 1000),
                                raw > 1000,
                            ),
                        ):
                            if not mask.any():
                                continue
                            if band != "all" and strict:
                                continue
                            part = index.loc[mask]
                            info = dict(
                                **fields,
                                band=band,
                                n=int(mask.sum()),
                                pairs=int(part.groupby(["site0", "site1"]).ngroups),
                                sites=int(
                                    len(np.unique(part[["site0", "site1"]].to_numpy()))
                                ),
                                minimum=raw[mask].min(),
                                median=np.median(raw[mask]),
                                maximum=raw[mask].max(),
                            )
                            for k, t in v.items():
                                values = metrics(z[mask], t[:, mask])
                                if band == "all":
                                    d = conf.loc[conf.name == k, "estimate"].item()
                                    np.testing.assert_allclose(
                                        values["rmse"], d, atol=1e-11
                                    )
                                scores.append(dict(**info, model=k, **values))
                    if layer:
                        for r in decompose(err):
                            parts.append(dict(**cols, n=len(index), **r))
    out = {}
    for tag, data in (
        ("estimates", pd.DataFrame(scores)),
        ("changes", pd.concat(ci, ignore_index=True)),
        ("layers", pd.DataFrame(parts)),
    ):
        name = "sounding_contrast_" + tag + ".csv"
        assert np.isfinite(data.select_dtypes("number")).all().all()
        table(HERE / name, data)
        out[name] = dict(rows=len(data), sha256=digest(HERE / name))
    dump(
        HERE / "sounding_contrast_checks.json",
        dict(
            plan=digest(PLAN),
            audit=provenance,
            files=out,
            draws=DRAWS,
            code=digest(__file__),
            inputs={
                k: digest(HERE / k)
                for k in (
                    "vertical_issue.py",
                    "vertical_score.py",
                    "layer_sources.json",
                    "vertical_predictions.json",
                    "resampling.py",
                    "column_total_scores.csv",
                )
            },
            source2019=digest(OLD / "provenance.json"),
            legacy=digest(OLD / "scores.csv"),
            sites=digest(H / "sonde_sites.csv"),
        ),
    )
    print(out, flush=True)


if __name__ == "__main__":
    main()
