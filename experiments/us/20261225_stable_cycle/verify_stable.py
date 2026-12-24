"""Separate scores and conditional uncertainty for the new 2026 block."""

from dataclasses import dataclass
from functools import cached_property
import numpy as np
import pandas as pd
from stable_design import F, SCORES, ORIG, CUT, END, REGIONS, frame, table, write
from stable_issue import BASES, METHODS, material, validate
from recent_series import read_part
from verification import (
    BANDS,
    METRICS,
    statistics,
    collapse,
    eligibility,
    averages,
    band_reduce,
)
from resampling import draw_blocks, station_stat, simultaneous


FAMILIES = {
    "stability": [("D31-90", k, "B") for k in ("S", "T", "R", "M")],
    "changes": [
        (e, k, "paired") for e in ("D8-30", "D31-90") for k in ("short_B", "lag")
    ],
    "early": [
        (e, k, "short_B") for e in ("D1-30", "D1-90") for k in ("B", "persistence")
    ],
}
ENDPOINTS = tuple(BANDS)
WEEKS = {f"W{i+1}": (7 * i + 1, min(90, 7 * i + 7)) for i in range(13)}
DAYS = {f"D{i}": (i, i) for i in range(1, 91)}
EXTRAS = {
    "sensitivity": [("D31-90", k, "B") for k in ("shared", "intercept")]
    + [(e, "ordinary", "paired") for e in ("D8-30", "D31-90")]
    + [(e, k, "short_S") for e in ("D1-30", "D1-90") for k in ("S", "persistence")]
}
TAGS = {**FAMILIES, **EXTRAS}
SEED = 20261225
REPS = 3999
SPANS = (90, 30, 120)
REQUIRED = list(dict.fromkeys(t for a in TAGS.values() for t in a))
INDEX = [
    (e, v)
    for e in ENDPOINTS
    for v in METHODS
    if any(e == j and (v == a or v == b) for j, a, b in REQUIRED)
]


def daily(x):
    assert x.ndim == 2
    return np.lib.stride_tricks.sliding_window_view(x[1:], 90, axis=0)


def weekly(x, support):
    return np.stack(
        [
            np.sum(
                x[..., i - 1 : j], -1, where=support[..., i - 1 : j], dtype=np.float64
            )
            for i, j in WEEKS.values()
        ],
        axis=-1,
    )


@dataclass
class Panel:
    region: str
    y: np.ndarray
    issued: dict
    xy: np.ndarray

    @cached_property
    def obs(self):
        return daily(self.y.astype(float))

    @cached_property
    def nobs(self):
        return np.isfinite(self.y).sum(0)

    @cached_property
    def valid(self):
        return np.isfinite(self.obs)

    @cached_property
    def count(self):
        return band_reduce(self.valid, self.valid)

    @cached_property
    def week_count(self):
        return weekly(self.valid, self.valid)

    def mean(self, x, series):
        if series == "band":
            return averages(x, self.valid, self.count)
        if series == "days":
            return x
        if series == "weeks":
            return weekly(x, self.valid) / np.maximum(1, self.week_count)
        raise KeyError(series)

    def mask(self, series="band", support="standard"):
        if series == "weeks":
            cutoff = 1 if support == "complete" else 0.8
            q = (
                self.week_count
                >= np.array([j - i + 1 for i, j in WEEKS.values()]) * cutoff
            )
            return q & (self.nobs[:, None] >= 180) & (q.sum(0) >= 30)
        return eligibility(
            self.obs, self.nobs, restriction=support, daily=(series == "days")
        )

    def scores(self):
        rows = []
        for series, items in [("band", BANDS), ("days", DAYS), ("weeks", WEEKS)]:
            t = self.mean(self.obs, series)
            for support in (
                ("standard",) if series == "days" else ("standard", "complete")
            ):
                keep = self.mask(series, support)
                for v, x in self.issued.items():
                    obs = statistics(self.mean(x, series), t, keep)
                    summary = collapse(obs)
                    d = pd.DataFrame(dict(endpoint=list(items), **summary))
                    rows.append(
                        d.assign(
                            region=self.region, series=series, support=support, model=v
                        )
                    )
        return pd.concat(rows, ignore_index=True)

    def loss(self):
        m = self.mask()
        truth = self.mean(self.obs, "band")
        losses = {}
        for v in dict.fromkeys(v for _, v in INDEX):
            u = self.mean(self.issued[v], "band")
            for e, k in INDEX:
                if k != v:
                    continue
                j = ENDPOINTS.index(e)
                losses[e, k] = np.square(u[..., j] - truth[..., j])
        return (
            np.stack([losses[k] for k in INDEX], axis=-1),
            m[..., [ENDPOINTS.index(e) for e, v in INDEX]],
        )


def load_panel(reg):
    u = read_part("target", reg)
    assert u["z"].shape == (END - CUT, len(u["stations"]))
    f, a = material(reg)
    validate(f)
    xy = frame(reg, "target")
    assert np.array_equal(a["names"], u["stations"]) and np.array_equal(
        xy.station, u["stations"]
    )
    return Panel(reg, u["z"], f, xy[["lat", "lon"]].to_numpy(float))


def spatial(loss, mask, xy, draws, seed):
    n = mask.sum(0)
    rms = np.sqrt(np.sum(loss, 0, where=mask) / np.maximum(n, 1))
    # All sites in a sampled 1 degree cell move together. Each original receiver
    # retains unit weight once per sampled copy of its cell.
    take = (n > 0).any(axis=1)
    assert (n > 0).any(axis=0).all()
    unit, z = np.unique(np.floor(xy[take]), axis=0, return_inverse=True)
    rng = np.random.default_rng(seed)
    parts = []
    left = draws
    for _ in range(100):
        w = rng.multinomial(len(unit), np.ones(len(unit)) / len(unit), size=left)[
            :, z.reshape(-1)
        ]
        den = w @ (n[take] > 0).astype(float)
        # In very small samples, redraw empty replicates as one set of paired weights.
        keep = (den > 0).all(axis=1)
        parts.append((w[keep] @ np.where(n[take] > 0, rms[take], 0)) / den[keep])
        left -= int(keep.sum())
        if left == 0:
            return np.concatenate(parts), len(unit)
    raise ValueError("Insufficient eligible spatial support")


def differences(x):
    d = {k: v for k, v in zip(INDEX, np.moveaxis(x, -1, 0))}
    return {
        fam: np.stack([d[e, c] - d[e, m] for e, c, m in items], axis=-1)
        for fam, items in TAGS.items()
    }


def resample(panel, reps=REPS):
    loss, mask = panel.loss()
    n = loss.shape[0]
    point = station_stat(loss, mask, np.ones((1, n)))[0]
    a = differences(point)
    s = {}
    for span in SPANS:
        w = draw_blocks(n, span, reps, np.random.default_rng(SEED + span))
        s[str(span)] = differences(station_stat(loss, mask, w))
    x, cells = spatial(loss, mask, panel.xy, reps, SEED + REGIONS.index(panel.region))
    s["spatial"] = differences(x)
    return a, s, cells


def adjusted(p):
    t = {}
    for i, reg in enumerate(REGIONS):
        t[reg] = resample(p[reg])
        print("resampled", reg, t[reg][2], flush=True)
    rows = []
    for fam, items in TAGS.items():
        region_points = np.stack([t[r][0][fam] for r in REGIONS])
        for how in [*map(str, SPANS), "spatial"]:
            region_reps = np.stack([t[r][1][how][fam] for r in REGIONS])
            for r in (*REGIONS, "mean"):
                if r == "mean":
                    point = region_points.mean(0)
                    reps = region_reps.mean(0)
                else:
                    point = region_points[REGIONS.index(r)]
                    reps = region_reps[REGIONS.index(r)]
                (low, high), critical = simultaneous(point, reps)
                assert low.shape == point.shape == high.shape
                for j, (e, c, m) in enumerate(items):
                    positive = int((region_points[:, j] > 0).sum())
                    rows.append(
                        dict(
                            family=fam,
                            region=r,
                            scheme=how,
                            endpoint=e,
                            base=c,
                            model=m,
                            gain=point[j],
                            lower=low[j],
                            upper=high[j],
                            positive=positive,
                            sd=reps[:, j].std(ddof=1),
                            critical=critical,
                        )
                    )
    return pd.DataFrame(rows), {r: t[r][2] for r in REGIONS}


def decide(summary):
    u = summary[(summary.region == "mean") & (summary.scheme == "90")]
    rules = []
    for fam in FAMILIES:
        for e, q in u[u.family == fam].groupby("endpoint"):
            assert len(q) == (4 if fam == "stability" else 2)
            ok = (q.lower > 0) & (q.positive >= 2)
            rules.append(
                dict(
                    family=fam,
                    endpoint=e,
                    contrasts=len(ok),
                    passed=int(ok.sum()),
                    joint=bool(ok.all()),
                )
            )
    return pd.DataFrame(rules)


def average(d):
    v = ["series", "support", "endpoint", "model"]
    assert not d.duplicated(["region", *v]).any() and set(d.region) == set(REGIONS)
    assert (d.sites > 0).all()
    order = list(METRICS[1:])
    g = d.groupby(v, sort=True)
    assert (g.size() == len(REGIONS)).all()
    out = g[order].mean().join(g[["sites", "records"]].sum()).reset_index()
    return out


def check(d, summary):
    t = d.set_index(["region", "series", "support", "endpoint", "model"])
    v = t.xs(("band", "standard"), level=["series", "support"]).rmse
    for u in summary.itertuples():
        e = u.endpoint
        delta = v[u.region, e, u.base] - v[u.region, e, u.model]
        assert abs(delta - u.gain) < 1e-9
    for e in ("D8-30", "D31-90", "D30", "D90"):
        for label in BASES:
            for reg in [*REGIONS, "mean"]:
                assert abs(v[reg, e, label] - v[reg, e, "short_" + label]) < 1e-9
    for e in ("D1", "D30", "D90"):
        np.testing.assert_allclose(
            t.xs(
                ("band", "standard", e), level=["series", "support", "endpoint"]
            ).rmse.sort_index(),
            t.xs(
                ("days", "standard", e), level=["series", "support", "endpoint"]
            ).rmse.sort_index(),
            atol=1e-9,
            rtol=0,
        )


def main():
    panels = {r: load_panel(r) for r in REGIONS}
    d = pd.concat([p.scores() for p in panels.values()], ignore_index=True)
    print("scored", len(d), flush=True)
    avg = average(d)
    ranges, cells = adjusted(panels)
    check(pd.concat([d, avg.assign(region="mean")], ignore_index=True), ranges)
    decision = decide(ranges)
    files = {
        k: table(SCORES / (k + ".csv"), v)
        for k, v in [
            ("mean", avg),
            ("bands", d[d.series == "band"]),
            ("weeks", d[d.series == "weeks"]),
            ("daily", d[d.series == "days"]),
            ("ranges", ranges),
            ("decision", decision),
        ]
    }
    write(
        SCORES / "summary.json",
        dict(
            replicates=REPS,
            cells=cells,
            seed=SEED,
            hashes=files,
            region_weight="equal",
            inference="conditional on this single partial year",
        ),
    )
    print(
        ranges[(ranges.scheme == "90") & (ranges.region == "mean")]
        .round(5)
        .to_string(index=False)
    )
    print(decision)


if __name__ == "__main__":
    main()
