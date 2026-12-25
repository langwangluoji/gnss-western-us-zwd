"""Exact sample decomposition of the improvement over two experts and a scalar mix."""

import numpy as np
import pandas as pd

from domain import HERE, digest, table, read, STORE
from resampling import time_sum, ratio, stats
from transfer_validation import diagnostics, check_fields
from frames import (
    REGIONS,
    LOCAL,
    PUBLIC,
    FIRST,
    file_for,
    context,
    labels,
    MEMBERS,
    positions,
)
from transfer_metrics import blocks_for


def moment(blocks, y, k, f, w, a, minimum=120):
    ok = np.isfinite(y)
    assert np.isfinite(k).all() and np.isfinite(f).all()
    # Summing 16 barycentric terms at a saturated corner can round to 1 + 3 ulps.
    # Keep the reconstructed weights intact when comparing with archived scores.
    eps = 32 * np.finfo(np.float64).eps
    assert np.isfinite(w).all() and -eps <= w.min() <= w.max() <= 1.0 + eps
    assert 0 <= a <= 1.0
    n = blocks.B @ time_sum(ok, blocks.t)
    eligible = (ok.sum(0) >= minimum)[None]
    keep = (n > 0) & eligible
    weights = blocks.station * keep

    def avg(x):
        return (blocks.B @ time_sum(np.where(ok, x, 0.0), blocks.t)) / np.maximum(
            n, 1.0
        )

    def macro(x):
        return ratio((weights * x).sum(1), weights.sum(1))

    ek = k - y
    ef = f - y
    diff = f - k
    A = diff**2
    B = ek**2 - ef**2
    u = w * (1 - w)
    m = avg(w)
    d = avg(A)
    b = avg(B)
    ubar = avg(u)
    wt = avg(w * B)
    div = avg(u * A)
    rk = np.sqrt(avg(ek**2))
    rf = np.sqrt(avg(ef**2))
    rs = np.sqrt(avg((ek + a * diff) ** 2))
    rc = np.sqrt(avg((ek + w * diff) ** 2))
    norm = lambda left: np.where(left + rc == 0.0, 1.0, left + rc)
    value = lambda x: macro(x / norm(rs))
    e0 = avg(ek)
    e1 = avg(ef)
    vk = avg(ek**2) - e0**2
    vf = avg(ef**2) - e1**2
    den = np.sqrt(np.maximum(vk * vf, 0.0))
    cov = avg(ek * ef) - e0 * e1
    corr = np.divide(cov, den, out=np.zeros_like(den), where=den > 1.0e-12)
    status = weights * (den > 1.0e-12)
    out = dict(
        krige=macro(rk),
        network=macro(rf),
        constant=macro(rs),
        gate=macro(rc),
        neural_weight=macro(m),
        temporal_sd=macro(np.sqrt(np.maximum(0.0, m * (1 - m) - ubar))),
        disagreement_rms=macro(np.sqrt(d)),
        win_fraction=macro(avg((B > 0).astype(float))),
        expert_corr=ratio((status * corr).sum(1), status.sum(1)),
        gain_over_K=macro(rk - rc),
        selection_K=macro(wt / norm(rk)),
        diversity_K=macro(div / norm(rk)),
        gain_over_F=macro(rf - rc),
        selection_F=macro((wt - b) / norm(rf)),
        diversity_F=macro(div / norm(rf)),
        gain_over_scalar=macro(rs - rc),
        mean_quality=value((m - a) * b),
        mean_diversity=value((m * (1 - m) - a * (1 - a)) * d),
        within_quality=value(wt - m * b),
        within_diversity=value(div - ubar * d),
        within_penalty=value((ubar - m * (1 - m)) * d),
    )
    out["site"] = out["mean_quality"] + out["mean_diversity"]
    out["within"] = (
        out["within_quality"] + out["within_diversity"] + out["within_penalty"]
    )
    for k in ("K", "F"):
        np.testing.assert_allclose(
            out["gain_over_" + k],
            out["selection_" + k] + out["diversity_" + k],
            atol=1.0e-8,
        )
    np.testing.assert_allclose(
        out["site"] + out["within"], out["gain_over_scalar"], atol=1.0e-8
    )
    return out


def analyse(r, data, y):
    _, n, _ = y.shape
    ts = data["ts"]
    blocks = blocks_for(r, ts, data["q"])
    features = diagnostics(data)
    with np.load(LOCAL / "wide" / f"{r}.npz") as pkt:
        k = pkt["wide"].astype(float)
        np.testing.assert_array_equal(pkt["ts"], ts)
    allseeds = []
    for seed in MEMBERS:
        if r == "west":
            path = STORE / "predicted" / f"full_relative_{seed}.npz"
        else:
            path = LOCAL / "issued" / r / f"relative_aligned_{seed}.npz"
        with np.load(path) as pkt:
            f = pkt["p"].astype(float)
        check, sequence = check_fields(r, seed, ts, features, f)
        assert check < 2.0e-7 and len(sequence) == 7
        rows = []
        for h in range(7):
            w = sequence[h]["context"]
            a = float(sequence[h]["scalar"][0, 0])
            z = moment(blocks, y[..., h], k, f[..., h], w, a)
            rows.append(z)
        allseeds.append(rows)
    means = {
        key: np.mean([[h[key] for h in seed] for seed in allseeds], axis=0)
        for key in allseeds[0][0]
    }
    return means


def flatten(result, r, changes):
    lines = []
    keys = ("gain_over_K", "gain_over_F", "gain_over_scalar")
    graph = "full_relative" if r == "west" else "relative_aligned"
    for i, ep in enumerate(("now", "h1", "h2", "h3", "h4", "h5", "h6", "future")):
        subset = {k: (x[i] if i < 7 else x[1:].mean(0)) for k, x in result.items()}
        stats_h = stats(subset).assign(region=r, endpoint=ep)
        # Every resample uses matched observations, weights, time anchors and station cells.
        for term, base in zip(keys, ("wide", graph, "scalar")):
            row = changes[
                (changes.region == r)
                & (changes.endpoint == ep)
                & (changes.sampling == "two_way")
                & (changes.name == f"context-{base}")
            ]
            current = stats_h[stats_h.name == term]
            a = row[["estimate", "hi", "lo"]].to_numpy(float)
            b = current[["estimate", "lo", "hi"]].to_numpy(float)
            assert a.shape == b.shape == (1, 3)
            np.testing.assert_allclose(a, -b, atol=1.0e-7, rtol=1.0e-7)
        lines.append(stats_h)
    return pd.concat(lines, ignore_index=True)


def western(sample, y, folder):
    changes = pd.read_csv(folder / "adapt_effects.csv")
    report = flatten(analyse("west", sample, y), "west", changes)
    table(folder / "adapt_mechanism.csv", report)
    print("Western mixing decomposition checked", flush=True)


def external():
    proof = read(PUBLIC / "score_check.json")
    for k, v in proof["results"].items():
        assert digest(PUBLIC / k) == v
    changes = pd.read_csv(PUBLIC / "effects.csv")
    combined = []
    frames = []
    for r in REGIONS:
        sample = context(r)[0]
        path = file_for(r, "target")
        assert (
            digest(path)
            == pd.read_csv(PUBLIC / "target_index.csv")
            .set_index("region")
            .loc[r, "series"]
        )
        with np.load(path) as pack:
            np.testing.assert_array_equal(pack["names"], positions(r)[1].station)
            y = labels(pack["z"], sample["ts"], FIRST)
        result = analyse(r, sample, y)
        combined.append(result)
        frames.append(flatten(result, r, changes))
        print(r, "moments checked", flush=True)
    mean = {k: np.mean([c[k] for c in combined], 0) for k in combined[0]}
    frames.append(flatten(mean, "eight", changes))
    report = pd.concat(frames, ignore_index=True)
    table(HERE / "regional_gate_mechanism.csv", report)
    print(
        report[(report.region == "eight") & (report.endpoint == "now")][
            ["name", "estimate", "lo", "hi"]
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    external()
