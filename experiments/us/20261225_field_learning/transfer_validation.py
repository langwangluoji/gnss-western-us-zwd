"""Check the transfer scores with independent arrays, gate code and aggregation."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

from domain import HERE, STORE, table, digest, dump, read

sys.path.insert(0, str(HERE / "regional"))
from frames import (
    BASE,
    PUBLIC,
    LOCAL,
    MEMBERS,
    REGIONS,
    FIRST,
    positions,
    file_for,
    context,
)
from regional_seal import require_record
from adjust_fields import OUTPUT


def diagnostics(data):
    g, q = [data[k].astype(float) for k in ("g", "q")]
    obs = data["z"][data["ts"] - int(data["start"])].astype(float)
    distance = np.linalg.norm(g[None, :, :2] - q[:, None, :2], axis=-1) * 1.0e3
    sep = 3 * (g[None, :, 2] - q[:, None, 2])
    result = []
    for start in range(0, len(obs), 40):
        a = obs[start : start + 40]
        raw = np.where(np.isfinite(a)[:, None, :], distance[None], np.inf)
        idx = np.argsort(raw, axis=2, kind="stable")[:, :, :8]
        row = np.arange(len(q))[None, :, None]
        dz = sep[row, idx]
        v = a[np.arange(len(a))[:, None, None], idx] * np.exp(np.clip(dz / 2.2, -1, 1))
        support = distance[row, idx]
        result.append(np.stack([support[:, :, 0], abs(dz[:, :, 0]), v.std(2)], -1))
    feat = np.concatenate(result)
    assert np.isfinite(feat).all()
    return feat


def gates(reg, seed, h, x, k, f):
    side = "western" if reg == "west" else "external"
    params = pd.read_csv(BASE / f"layers_coefficients_{side}.csv")
    keep = params[(params.region == reg) & (params.lead == h) & (params.seed == seed)]
    a = np.concatenate([x, np.abs(f - k)[..., None]], axis=2)
    t = a / (a + [50, 0.5, 10, 10])
    result = {}
    for name, sub in keep.groupby("layer"):
        if name in ("blend", "scalar"):
            result[name] = np.full_like(k, sub.neural_weight.item())
        else:
            w = np.zeros_like(k, dtype=float)
            for row in sub.itertuples():
                bits = [int(c) for c in row.corner[1:]]
                col = np.prod(
                    [
                        t[..., j] if bit == 1 else (1 - t[..., j])
                        for j, bit in enumerate(bits)
                    ],
                    axis=0,
                )
                w += row.neural_weight * col
            result[name] = w
    return result


def check_fields(r, seed, ts, features, f):
    assert np.isfinite(f).all()
    with (
        np.load(LOCAL / "wide" / f"{r}.npz") as base,
        np.load(OUTPUT / r / f"{seed}.npz") as p,
    ):
        for packet in (p, base):
            np.testing.assert_array_equal(ts, packet["ts"])
        diff = 0.0
        masses = []
        for h in range(7):
            hx = gates(r, seed, h, features, base["wide"], f[..., h])
            for name, w in hx.items():
                k = base["local" if name == "blend" else "wide"]
                pred = w * f[..., h] + (1 - w) * k
                diff = max(diff, float(np.abs(pred - p[name][..., h]).max()))
            masses.append(hx)
    assert diff < 2.0e-7, diff
    return diff, masses


def independent_score(y, p):
    e = np.square(np.asarray(y, float) - np.asarray(p, float))
    n = np.sum(np.isfinite(e), axis=0)
    selected = n >= 120
    score = np.sqrt(np.nansum(e, axis=0) / np.maximum(n, 1))
    return np.array([np.average(score[:, i], weights=selected[:, i]) for i in range(7)])


def check():
    proof = require_record()
    per_seed = pd.read_csv(PUBLIC / "by_seed.csv", dtype={"model": str})
    all_regions = pd.read_csv(PUBLIC / "scores.csv", dtype={"model": str}).query(
        "year=='all'"
    )
    metrics = ["now"] + [f"h{k}" for k in range(1, 7)] + ["future"]
    out = []
    for region in REGIONS:
        data, _, _ = context(region)
        ts = data["ts"]
        f = diagnostics(data)
        truth = file_for(region, "target")
        expected = pd.read_csv(PUBLIC / "target_index.csv").set_index("region")
        assert digest(truth) == expected.loc[region, "series"]
        with np.load(truth) as z:
            idt = ts - FIRST
            values = z["z"].astype(float)
            np.testing.assert_array_equal(z["names"], positions(region)[1].station)
            y = np.stack(
                [
                    np.pad(values, ((0, 6), (0, 0)), constant_values=np.nan)[idt + i]
                    for i in range(7)
                ],
                2,
            )
        check_y = int(np.isfinite(y[..., 0]).sum())
        observed = per_seed[per_seed.region == region]
        maximum = 0.0
        for s in MEMBERS:
            with np.load(LOCAL / "issued" / region / f"relative_aligned_{s}.npz") as a:
                diff, _ = check_fields(region, s, ts, f, a["p"].astype(float))
            maximum = max(maximum, diff)
        scores = {}
        for _, row in observed.iterrows():
            method, seed = row.model, row.seed
            if seed == 0:
                directory = "wide" if method == "wide" else "kriging"
                with np.load(LOCAL / directory / f"{region}.npz") as a:
                    p = a[method][..., None]
            elif method in (
                "half",
                "blend",
                "half_wide",
                "scalar",
                "geometry",
                "context",
            ):
                with np.load(OUTPUT / region / f"{seed}.npz") as a:
                    p = a[method]
            else:
                with np.load(LOCAL / "issued" / region / f"{method}_{seed}.npz") as a:
                    p = a["p"]
            v = independent_score(y, p)
            v = np.r_[v, np.mean(v[1:])]
            np.testing.assert_allclose(row[metrics].to_numpy(float), v, rtol=1.0e-9)
            scores.setdefault(method, []).append(v)
        m = all_regions[all_regions.region == region].set_index("model")
        for name, values in scores.items():
            assert len(values) in (1, 2)
            np.testing.assert_allclose(
                np.mean(values, axis=0),
                m.loc[name, metrics].to_numpy(float),
                rtol=1.0e-9,
            )
        out.append(
            dict(
                region=region,
                current_records=check_y,
                sites=len(f[0]),
                forecasts=len(observed),
                models=len(m),
                max_gate_error_mm=maximum,
            )
        )
    pairs = pd.read_csv(PUBLIC / "effects.csv", dtype={"name": str})
    for group in ("eight", "southern"):
        pick = REGIONS if group == "eight" else ("australia", "zealand")
        collect = all_regions[all_regions.region.isin(pick)].groupby("model")
        avg = collect[metrics].mean()[collect.size() == len(pick)]
        published = all_regions[all_regions.region == group].set_index("model")
        np.testing.assert_allclose(
            avg.values, published.loc[avg.index, metrics], rtol=1.0e-9
        )
        for row in pairs[pairs.region == group].itertuples():
            a, b = row.name.split("-")
            change = avg.loc[a, row.endpoint] - avg.loc[b, row.endpoint]
            assert abs(row.estimate - change) < 1.0e-8 and row.valid_draws == 4096
    report = dict(
        program=digest(Path(__file__)),
        forecast=proof["published"],
        rows=out,
        results={p.name: digest(p) for p in sorted(PUBLIC.glob("*.csv"))},
    )
    dump(PUBLIC / "score_check.json", report)
    print("Recomputed all regional scores", pd.DataFrame(out).to_string(index=False))


if __name__ == "__main__":
    check()
