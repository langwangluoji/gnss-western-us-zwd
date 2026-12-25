"""Paired verification. Temporal uncertainty uses the same starts in all three regions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from center_frame import (
    U,
    STORE,
    REGIONS,
    PERIOD,
    FULL,
    SEED,
    SCORES,
    TARGETS,
    SEALED,
    write,
    digest,
    query,
    table,
    load,
)
from center_issue import METHODS, material, validate
from center_outcomes import guard, observed
from verify_stable import Panel as BasePanel, ENDPOINTS
from spec import BANDS
from intervals import intervals, combine, signflip, REPS
from resampling import station_stat, draw_blocks, simultaneous

TA = ("D1-30", "D1-90")
TB = ("D8-30", "D31-90")
TESTS = {
    "near": [(e, c, "center_L") for e in TA for c in ("L", "S", "offset_L")],
    "far": [(e, c, "center_G") for e in TB for c in ("G", "S", "offset_G")],
    "fitted": [(e, c, "blend") for e in TA for c in ("S", "L")]
    + [(e, c, "blend") for e in TB for c in ("S", "center_G")],
}
OTHERS = (
    [(e, "blend_L", "blend") for e in TA]
    + [
        (e, k, m)
        for m, base, bands in (
            ("center_L", "mean_L", TA),
            ("center_G", "mean_G", TB),
            ("blend", "L", TA + TB),
        )
        for e in bands
        for k in (base, "persistence")
    ]
    + [(e, c, "center_L") for e in ("D1", "D1-7") for c in ("L", "S")]
    + [
        (e, c, m)
        for e in ("D30", "D90")
        for m in ("center_G", "blend")
        for c in ("S", "G")
    ]
)
ALL = {**TESTS, "descriptive": OTHERS}
COLS = [(f, e, c, m) for f, items in ALL.items() for e, c, m in items]
INDEX = list(dict.fromkeys((e, v) for _, e, c, m in COLS for v in (c, m)))
SPANS = (90, 30, 120)
WORK = STORE / "assessment"


class Panel(BasePanel):
    def mean(self, x, series):
        if series != "band":
            return super().mean(x, series)
        # Sum only the specified dates so an earlier change cannot affect
        # floating-point arithmetic on an identical later forecast.
        out = []
        for a, b in BANDS.values():
            t = self.valid[..., a - 1 : b]
            f = x[..., a - 1 : b]
            out.append(np.sum(f, axis=-1, where=t, dtype=float) / t.sum(-1).clip(min=1))
        return np.stack(out, axis=-1)


KEYS = ["series", "support", "endpoint", "model"]
METRICS = ["rmse", "mse", "bias", "mae", "target"]


def get(r, y):
    values, a, _ = material(r, y)
    validate(values, y, r)
    v = observed(r, y)
    geom = query(r)
    assert np.array_equal(geom.station, a["names"])
    return Panel(r, v, values, geom[["lat", "lon"]].to_numpy(float))


def inputs(p):
    m = p.mask()
    truth = p.mean(p.obs, "band")
    losses = {}
    for k in dict.fromkeys(k for e, k in INDEX):
        forecasts = p.mean(p.issued[k], "band")
        for e, v in INDEX:
            if k != v:
                continue
            j = ENDPOINTS.index(e)
            losses[e, v] = np.square(forecasts[..., j] - truth[..., j])
    z = np.stack([losses[k] for k in INDEX], axis=2)
    ok = m[..., [ENDPOINTS.index(e) for e, k in INDEX]]
    assert np.isfinite(z[ok]).all() and ok.sum((0, 1)).min() > 0
    return z, ok


def delta(a):
    lookup = {k: v for k, v in zip(INDEX, np.moveaxis(a, -1, 0))}
    return np.stack([lookup[(e, c)] - lookup[(e, m)] for _, e, c, m in COLS], axis=-1)


def draws(p, y, reps=REPS):
    loss, mask = inputs(p)
    n = len(loss)
    point = delta(station_stat(loss, mask, np.ones((1, n))))[0]
    variations = []
    for span in SPANS:
        w = draw_blocks(n, span, reps, np.random.default_rng(SEED + y * 1000 + span))
        sample = delta(station_stat(loss, mask, w))
        variations.append(sample)
    return point, np.stack(variations)


def consistency(d, point):
    u = d[(d.series == "band") & (d.support == "standard")].set_index(
        ["model", "endpoint"]
    )
    ref = np.array([u.at[(c, e), "rmse"] - u.at[(m, e), "rmse"] for _, e, c, m in COLS])
    np.testing.assert_allclose(ref, point, atol=5.0e-9, rtol=0.0)
    for e in ("D8-30", "D31-90", "D30", "D90"):
        for k in ("L", "mean_L", "offset_L", "center_L", "blend_L"):
            assert abs(u.at[(k, e), "rmse"] - u.at[("S", e), "rmse"]) < 1.0e-9
    assert u.index.is_unique


def compute(job):
    r, y = job
    guard()
    p = get(r, y)
    d = p.scores().assign(year=y)
    assert not d.duplicated(KEYS).any() and (d[d.support == "standard"].sites > 0).all()
    v, rep = draws(p, y)
    consistency(d, v)
    print(r, y, len(d), flush=True)
    return d, v, rep


def summarize(fr, by):
    # Keep only complete comparison cells. Report their coverage explicitly.
    cols = by + KEYS
    g = fr.groupby(cols)
    a = g[METRICS].mean()
    counts = g.agg(
        site_years=("sites", "sum"),
        cases=("records", "sum"),
        available=("rmse", "count"),
        planned=("rmse", "size"),
    )
    a.loc[counts.available != counts.planned, :] = np.nan
    return a.join(counts).reset_index()


def annual_results(t):
    assert set(t.region) == set(REGIONS) and set(t.year) == set(PERIOD)
    out = []
    for period, part in (("2019-25", t[t.year < 2026]), ("2026", t[t.year == 2026])):
        local = summarize(part, ["region"])
        mean = summarize(part, []).assign(region="mean")
        out.extend([x.assign(period=period) for x in (local, mean)])
    d = pd.concat(out, ignore_index=True)
    assert (
        d[d.support == "standard"].available == d[d.support == "standard"].planned
    ).all()
    return d


def partial_limits(point, rep):
    both, critical = simultaneous(point, rep)
    lower, upper = np.quantile(rep, [0.025, 0.975], axis=0)
    return dict(
        gain=point,
        lower=lower,
        upper=upper,
        sim_low=both[0],
        sim_high=both[1],
        sd=rep.std(0, ddof=1),
        critical=np.full_like(point, critical),
    )


def report(points, samples):
    assert points.shape == (len(PERIOD), len(REGIONS), len(COLS))
    assert samples.shape[:3] == (len(PERIOD), len(REGIONS), len(SPANS))
    output = []
    for fam in ALL:
        sel = [k for k, c in enumerate(COLS) if c[0] == fam]
        rows = [
            dict(family=f, endpoint=e, baseline=c, model=m)
            for f, e, c, m in (COLS[k] for k in sel)
        ]
        regions = (points[:-1].mean(0)[:, sel] > 1e-8).sum(0)
        partial = (points[-1][:, sel] > 1e-8).sum(0)
        for i, r in enumerate((*REGIONS, "mean")):
            annual = points[:, i] if r != "mean" else points.mean(1)
            draw = samples[:, i] if r != "mean" else samples.mean(1)
            a = annual[:, sel]
            b = draw[..., sel]
            flip, adj = signflip(a[:-1])
            for k, span in enumerate(SPANS):
                # 2026 has no resampling of years.
                modes = combine(a[:-1], b[:-1, k], seed=SEED)
                for mode, v in modes.items():
                    if span != 90 and mode != "combined":
                        continue
                    summary = intervals(a[:-1], v)
                    output.append(
                        pd.DataFrame(rows).assign(
                            region=r,
                            period="2019-25",
                            span=span,
                            mode=mode,
                            years=len(FULL),
                            positive_regions=regions,
                            flip=flip,
                            flip_adjusted=adj,
                            **summary,
                        )
                    )
                if span == 90:
                    output.append(
                        pd.DataFrame(rows).assign(
                            region=r,
                            period="2026",
                            span=span,
                            mode="within",
                            years=1,
                            positive_regions=partial,
                            **partial_limits(a[-1], b[-1, k]),
                        )
                    )
    return pd.concat(output, ignore_index=True)


def decide(t):
    chosen = t[
        (t.region == "mean")
        & (t.period == "2019-25")
        & (t["mode"] == "combined")
        & (t.span == 90)
    ]
    final = []
    for fam, v in TESTS.items():
        for e in dict.fromkeys(k[0] for k in v):
            s = chosen[(chosen.family == fam) & (chosen.endpoint == e)]
            assert len(s) == (2 if fam == "fitted" else 3)
            ok = (s.sim_low > 0) & (s.positive_regions >= 2) & (s.positive >= 5)
            final.append(
                dict(
                    family=fam,
                    endpoint=e,
                    contrasts=len(s),
                    passed=int(ok.sum()),
                    joint=bool(ok.all()),
                )
            )
    return pd.DataFrame(final)


def main(workers):
    revision = guard()
    jobs = [(r, y) for y in PERIOD for r in REGIONS]
    with ProcessPoolExecutor(workers) as pool:
        t, pts, reps = zip(*pool.map(compute, jobs))
    d = pd.concat(t, ignore_index=True)
    assert not d.duplicated(["region", "year", *KEYS]).any()
    points = np.stack(pts).reshape(len(PERIOD), len(REGIONS), len(COLS))
    samples = np.stack(reps).reshape(
        len(PERIOD), len(REGIONS), len(SPANS), REPS, len(COLS)
    )
    overall = annual_results(d)
    ci = report(points, samples)
    rules = decide(ci)
    vals = (
        overall[(overall.series == "band") & (overall.support == "standard")]
        .set_index(["period", "region", "model", "endpoint"])
        .rmse
    )
    for j in ci.itertuples():
        u = (
            vals[j.period, j.region, j.baseline, j.endpoint]
            - vals[j.period, j.region, j.model, j.endpoint]
        )
        assert abs(u - j.gain) < 1e-8
    WORK.mkdir(exist_ok=True, parents=True)
    raw = WORK / "blocks.npz"
    if raw.exists():
        with np.load(raw) as x:
            for k, v in [("points", points), ("samples", samples)]:
                np.testing.assert_allclose(v, x[k], rtol=0.0, atol=1e-10)
    else:
        np.savez(raw, points=points, samples=samples)
    out = {}
    for name, t in [
        ("annual", d[d.series == "band"]),
        ("weekly", d[d.series == "weeks"]),
        ("daily", d[d.series == "days"]),
        ("summary", overall),
        ("intervals", ci),
        ("decisions", rules),
    ]:
        out[name] = table(SCORES / (name + ".csv"), t)
    write(
        SCORES / "receipt.json",
        dict(
            revision=revision,
            seal=digest(SEALED),
            observations=digest(TARGETS),
            resamples=REPS,
            draws=digest(raw),
            seed=SEED,
            spans=list(SPANS),
            tables=out,
        ),
    )
    print(
        ci[
            (ci.region == "mean")
            & (ci.period == "2019-25")
            & (ci["mode"] == "combined")
            & (ci.span == 90)
            & (ci.family != "descriptive")
        ][
            [
                "family",
                "endpoint",
                "baseline",
                "model",
                "gain",
                "sim_low",
                "sim_high",
                "positive",
                "positive_regions",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )
    print(rules.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", choices=[1, 2, 3], type=int, default=3)
    main(ap.parse_args().workers)
