"""Score a frozen search vector and its interventions against western ascents.

Measurements are verification outcomes. No observed wind enters any network.
"""

import numpy as np
import pandas as pd

from domain import HERE, read, digest, table, dump, utc
from vertical_issue import LAYOUTS, SEEDS
from resampling import multiplicities, ratio, stats, DRAWS
from wind_profiles import PERIODS, N, HOME, META, selection, metadata, grid_matrix
from wind_issue import OUT, SCENARIOS, PLAN, verify, select_times

FAMILY = (
    "v0_column_centred_D",
    "v6_column_centred_D",
    "igra_full_macro_motion-zero",
    "igra_full_macro_motion-reverse",
)
SAMPLING = ("crossed", "time")


def group_ids(data, eligible, minimum=8):
    g = data.loc[eligible, ["station", "nominal"]].copy()
    g["ym"] = g.nominal.dt.year * 100 + g.nominal.dt.month
    g["cycle"] = g.nominal.dt.hour
    label = g.groupby(["station", "ym", "cycle"]).ngroup().to_numpy()
    counts = np.bincount(label)
    keep = counts[label] >= minimum
    rows = np.flatnonzero(eligible)[keep]
    _, ix = np.unique(label[keep], return_inverse=True)
    return rows, ix.ravel()


def centred(arr, group):
    avg = (
        np.column_stack([np.bincount(group, weights=k) for k in arr.T])
        / np.bincount(group)[:, None]
    )
    return arr - avg[group]


def changes(data, ix):
    series = data.iloc[ix]
    h = series.nominal.to_numpy(dtype="datetime64[h]").astype("i8")
    key = pd.MultiIndex.from_arrays([series.station, h])
    assert key.is_unique
    prev = key.get_indexer(pd.MultiIndex.from_arrays([series.station, h - 24]))
    k = np.flatnonzero(prev >= 0)
    return prev[k], k


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


class Resample:
    """Fixed site means for anomalies. Paired station and time sampling."""

    def __init__(self, data, first_year, draws=DRAWS):
        self.names, self.site = np.unique(data.station, return_inverse=True)
        self.site = self.site.ravel()
        period = (data.hour.to_numpy(int) - utc(f"{first_year}-01-01")) // (14 * 24)
        assert period.min() >= 0
        cnt = int(period.max() + 1)
        self.shape = (cnt, len(self.names))
        self.label = period * len(self.names) + self.site
        rng = np.random.default_rng(7711 + int(first_year))
        self.B = multiplicities(cnt, draws, rng)
        A = multiplicities(len(self.names), draws, rng)
        self.A = np.stack([A, np.ones_like(A)])
        self.W = np.concatenate(
            [self.B[:, :, None] * v[:, None, :] for v in self.A], axis=0
        ).reshape(2 * (draws + 1), -1)
        self.draws = draws

    def sums(self, rows, y):
        return np.bincount(self.label[rows], weights=y, minlength=np.prod(self.shape))

    def total(self, rows, y):
        mat = np.column_stack([self.sums(rows, v) for v in y])
        return (self.W @ mat).reshape(2, self.draws + 1, -1).transpose(2, 0, 1)

    def rmse(self, rows, error):
        se = self.sums(rows, error**2).reshape(self.shape)
        raw = self.sums(rows, None).reshape(self.shape)
        mass = self.B @ se
        freq = self.B @ raw
        rms = np.sqrt(ratio(mass, freq))
        valid = np.isfinite(rms)
        macro = ratio((np.nan_to_num(rms) * self.A).sum(-1), (valid * self.A).sum(-1))
        pooled = np.sqrt(ratio((mass * self.A).sum(-1), (freq * self.A).sum(-1)))
        return macro, pooled, rms[0]


def agreement(A, B, rows, boot):
    if not np.isfinite(A).all() or not np.isfinite(B).all() or A.shape != B.shape:
        raise ValueError("Need matched finite vector observations")
    a, d, r = dot(A, A), dot(B, B), dot(A, B)
    fast = (a >= 25) & (d >= 25)
    n, x, y, z, f, c = boot.total(
        rows,
        [
            None,
            a,
            d,
            r,
            fast,
            np.divide(r, np.sqrt(a * d), out=np.zeros_like(a), where=fast),
        ],
    )
    assert n[0, 0] == len(rows)
    fit = dict(
        D=ratio(z, np.sqrt(x * y)),
        vector_rmse=np.sqrt(np.maximum(0, ratio(x + y - 2 * z, n))),
        graph_rms=np.sqrt(ratio(x, n)),
        wind_rms=np.sqrt(ratio(y, n)),
        fast_cosine=ratio(c, f),
        fast_share=ratio(f, n),
        dot_mean=ratio(z, n),
    )
    # Record station-wise support. A zero-energy site has undefined D.
    detail = np.column_stack(
        [
            np.bincount(boot.site[rows], weights=t, minlength=len(boot.names))
            for t in (None, a, d, r)
        ]
    )
    total = detail.sum(0)
    np.testing.assert_allclose(
        fit["D"][0, 0], total[3] / np.sqrt(total[1] * total[2]), atol=1e-12
    )
    return fit, detail


def structure(d, forecast, wind, boot):
    site_rows = []
    metrics = {}
    group_stats = []
    before = 0.0
    valid = d.share.to_numpy() >= 0.90
    available = valid & np.isfinite(wind["surface"]).all(1)
    for tag in ["v0", "v6"]:
        for key, current in (
            ("column", valid),
            ("same", available),
            ("surface", available),
        ):
            w = wind["surface" if key == "surface" else "column"]
            ix, group = group_ids(d, current)
            left, right = changes(d, ix)
            A = forecast[tag][ix]
            B = w[ix]
            Ac = centred(A, group)
            Bc = centred(B, group)
            random = dot(A - Ac, B - Bc).mean()
            if key == "column":
                before = max(
                    before, float(abs(dot(A, B).mean() - random - dot(Ac, Bc).mean()))
                )
            group_stats.append(
                dict(
                    vector=tag,
                    target=key,
                    profiles=len(ix),
                    groups=int(group.max() + 1),
                    differences=len(right),
                    stations=len(set(d.station.iloc[ix])),
                    raw=dot(A, B).mean(),
                    permuted=random,
                    centred=dot(Ac, Bc).mean(),
                )
            )
            for name, X, Y, rows in [
                ("raw", A, B, ix),
                ("centred", Ac, Bc, ix),
                ("change", A[right] - A[left], B[right] - B[left], ix[right]),
            ]:
                fit, detail = agreement(X, Y, rows, boot)
                for s, value in fit.items():
                    metrics[f"{tag}_{key}_{name}_{s}"] = value
                if key != "column":
                    continue
                drop = detail.sum(0)[None, :] - detail
                for label, (n, a, b, r), (_, da, db, dr) in zip(
                    boot.names, detail, drop
                ):
                    if n:
                        site_rows.append(
                            dict(
                                station=label,
                                vector=tag,
                                transform=name,
                                n=int(n),
                                D=r / np.sqrt(a * b) if a * b > 0 else np.nan,
                                without=dr / np.sqrt(da * db),
                                graph_rms=np.sqrt(a / n),
                                wind_rms=np.sqrt(b / n),
                            )
                        )
        for name in ("raw", "centred", "change"):
            metrics[f"{tag}_column-surface_{name}_D"] = (
                metrics[f"{tag}_same_{name}_D"] - metrics[f"{tag}_surface_{name}_D"]
            )
    if before > 2e-8:
        raise ValueError("Centred-product failure")
    return metrics, site_rows, group_stats, before


def accuracy(d, forecast, wind, boot):
    metrics = {}
    rows = []
    strata = []
    a = forecast["v6"]
    b = wind["column"]
    x = dot(a, b)
    valid = d.share.to_numpy() >= 0.9
    ix, _ = group_ids(d, valid)
    fast = (dot(a, a) >= 25) & (dot(b, b) >= 25)
    targets = {"igra": d.integral.to_numpy()}
    if "local_ground" in d.columns:
        targets["local"] = d.local_ground.to_numpy()
    for key, y in targets.items():
        assert np.isfinite(y).all()
        for condition, positions in [("full", np.arange(len(d))), ("eligible", ix)]:
            for scenario in SCENARIOS:
                macro, pool, sites = boot.rmse(
                    positions, (forecast[scenario] - y)[positions]
                )
                metrics[f"{key}_{condition}_macro_{scenario}"] = macro
                metrics[f"{key}_{condition}_pool_{scenario}"] = pool
                ns = np.bincount(boot.site[positions], minlength=len(boot.names))
                for site, count, value in zip(boot.names, ns, sites):
                    if count:
                        rows.append(
                            dict(
                                station=site,
                                target=key,
                                panel=condition,
                                scenario=scenario,
                                n=count,
                                rmse=value,
                            )
                        )
            for metric in ("macro", "pool"):
                prefix = f"{key}_{condition}_{metric}_"
                for other in SCENARIOS[1:]:
                    metrics[prefix + "motion-" + other] = (
                        metrics[prefix + "motion"] - metrics[prefix + other]
                    )
        for category, subset in [("positive", x > 0), ("other", x <= 0)]:
            j = ix[(fast & subset)[ix]]
            if len(j) == 0:
                continue
            mse = {tag: np.mean((forecast[tag][j] - y[j]) ** 2) for tag in SCENARIOS}
            strata.append(
                dict(
                    target=key,
                    alignment=category,
                    n=len(j),
                    **mse,
                    change_zero=mse["motion"] - mse["zero"],
                    change_reverse=mse["motion"] - mse["reverse"],
                )
            )
    return metrics, rows, strata


def get_measurements(period):
    meta = read(META)
    rec = meta["records"][period]
    assert meta["plan"] == digest(PLAN) and meta["code"] == digest(
        HERE / "wind_profiles.py"
    )
    path = HOME / (period + ".csv")
    assert rec["file"] == digest(path)
    d = pd.read_csv(path, parse_dates=["nominal"])
    base = selection(period)
    keys = ["station", "hour", "nominal"]
    pd.testing.assert_frame_equal(d[keys], base[keys], check_dtype=False)
    assert len(d) == N[period] and (d.share >= 0.90).sum() == rec["admitted"]
    pos = metadata(period).set_index("station").loc[d.station]
    matrix = grid_matrix(pos.lat.to_numpy(), pos.lon.to_numpy())
    data = {"column": d[["east", "north"]], "surface": d[["low_east", "low_north"]]}
    wind = {k: np.einsum("ijk,ik->ij", matrix, v.to_numpy()) for k, v in data.items()}
    return base.assign(share=d.share), wind


def members(period, d):
    for seed in SEEDS:
        for layout in LAYOUTS if period == "2019" else ["ngl"]:
            with np.load(OUT / f"{layout}_{seed}.npz") as f:
                h = select_times(f["ts"], d.hour.to_numpy())
                s = pd.Index(f["sites"]).get_indexer(d.station)
                assert min(s) >= 0
                pack = {k: f[k][h, s].astype(float) for k in (*SCENARIOS, "v0", "v6")}
            yield seed, layout, pack


def main():
    info = dict(
        issued=verify(),
        profiles=digest(META),
        plan=digest(PLAN),
        code=digest(HERE / "wind_scores.py"),
        permutation_error=0,
    )
    estimates = []
    sections = {k: [] for k in ("members", "sites", "dot", "rmse", "strata")}
    for period in PERIODS:
        d, wind = get_measurements(period)
        boot = Resample(d, int(period[:4]))
        record = []
        for seed, layout, pack in members(period, d):
            meta = dict(period=period, seed=seed, layout=layout)
            stats1, sites, groups, diff = structure(d, pack, wind, boot)
            stats2, err, strata = accuracy(d, pack, wind, boot)
            info["permutation_error"] = max(info["permutation_error"], diff)
            summary = {**stats1, **stats2}
            detail = [dict(metric=k, estimate=t[0, 0]) for k, t in summary.items()]
            record.append(summary)
            for key, rows in zip(sections, [detail, sites, groups, err, strata]):
                sections[key].extend(dict(**meta, **row) for row in rows)
            print(meta, [round(summary[k][0, 0], 4) for k in FAMILY], flush=True)
        for i, method in enumerate(SAMPLING):
            combined = {
                k: np.mean([r[k][i] for r in record], axis=0) for k in record[0]
            }
            family = FAMILY if period == "2022-25" else None
            panel = stats(combined, simultaneous=family)
            estimates.append(panel.assign(period=period, sampling=method))
    table(HERE / "wind_results.csv", pd.concat(estimates, ignore_index=True))
    for key, data in sections.items():
        table(HERE / f"wind_{key}.csv", pd.DataFrame(data))
    dump(HERE / "wind_checks.json", info)


if __name__ == "__main__":
    main()
