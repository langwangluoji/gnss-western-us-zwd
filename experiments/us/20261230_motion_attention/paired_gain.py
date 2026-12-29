"""Post hoc risk decomposition for the existing paired simulations. No new draws or fits."""

import argparse
from itertools import product

import numpy as np
import pandas as pd

from verify_public import ROOT, bands, csv, verify_files

GROUP = ["backbone", "output", "h", "control"]
INDEX = ["template", "seed", "mask"]
TERMS = ["gain", "conditional_mean", "response_gain", "alignment_gain", "energy_cost"]
MOMENTS = ["information", "common", "excess", "useful", "alignment", "response"]
OUT = ROOT / "paired_gain.csv"
MEANS = ROOT / "paired_spatial_mean.csv"


def project(v, name):
    """Disjoint query pairs. Each pair's squared difference contributes one quarter."""
    if name == "point":
        return v
    avg = v.mean(-1, keepdims=True)
    if name == "mean":
        return avg
    if name == "centered":
        return v - avg
    if name == "between":
        return (v[..., ::2] + v[..., 1::2]) / 2 - avg
    if name == "pair":
        return v[..., ::2] - v[..., 1::2]
    raise ValueError(name)


def expand(raw, means):
    ix = ["backbone", "arm", "h", *INDEX]
    p, r = [
        raw[raw.output == k].set_index(ix)[MOMENTS].sort_index()
        for k in ("point", "pair")
    ]
    mean = means.set_index(ix)[MOMENTS].sort_index()
    assert (
        mean.index.equals(p.index) and mean.index.equals(r.index) and len(mean) == 1152
    )
    centered = p - mean
    blocks = dict(
        point=p, mean=mean, centered=centered, between=centered - r / 4, pair=r
    )
    values = pd.concat(
        [v.reset_index().assign(output=k) for k, v in blocks.items()], ignore_index=True
    )
    assert values[["information", "response", "excess"]].min().min() > -1e-10
    assert (values.alignment**2 <= values.information * values.response + 1e-10).all()
    return values


def estimates(data):
    """Positive gains favor S. Subtract the energy cost. Pool both masks equally."""
    rows, columns = [], []
    complete = pd.MultiIndex.from_product(
        [range(200, 224), [17, 42], ["block", "spread"]], names=INDEX
    )
    for key, v in data.groupby(GROUP[:3]):
        models = {}
        for arm, group in v.groupby("arm"):
            a = group.set_index(INDEX).sort_index()
            assert a.index.equals(complete)
            models[arm] = a
        for ctrl in ["unsigned", "native"]:
            f, g = models["signed"], models[ctrl]
            np.testing.assert_allclose(f.information, g.information, atol=1e-12, rtol=0)
            delta = pd.DataFrame(
                {
                    "gain": g.excess - f.excess,
                    "conditional_mean": g.common - f.common,
                    "response_gain": f.useful - g.useful,
                    "alignment_gain": 2 * (f.alignment - g.alignment),
                    "energy_cost": f.response - g.response,
                }
            )
            np.testing.assert_allclose(
                delta.gain,
                delta.conditional_mean + delta.response_gain,
                atol=2e-11,
                rtol=0,
            )
            np.testing.assert_allclose(
                delta.response_gain,
                delta.alignment_gain - delta.energy_cost,
                atol=2e-11,
                rtol=0,
            )
            for name, values in delta.items():
                columns.append(values.groupby("template").mean().to_numpy())
                rows.append(
                    dict(zip(GROUP, (*key, ctrl)))
                    | dict(term=name)
                    | {
                        "seed" + str(k): x
                        for k, x in values.groupby("seed").mean().items()
                    }
                    | values.groupby("mask").mean().to_dict()
                )
    x = np.stack(columns, axis=1)
    assert x.shape == (24, 200) and np.isfinite(x).all()
    table = pd.DataFrame(rows)
    table[["estimate", "sim_lo", "sim_hi"]] = bands(x, 811091)
    return table


def replay(raw):
    """Independent D,T cross-products of fixed predictions and exact posterior means."""
    from conditional_replay import load
    from predict_motion import stored, PRED
    from panel_motion import CACHE
    from innovation_score import components
    from world import sha

    manifest = verify_files("innovation")
    assert sha(CACHE / "innovation.json") == manifest["replicate"]
    for k, digest in manifest["metadata"].items():
        assert sha(PRED / "innovation" / (k + ".json")) == digest

    assert (CACHE / "main.json").is_file()
    keys, first, twin = load()
    tags = pd.DataFrame([k[1:] for k in keys], columns=["template", "layout", "mask"])

    def targets(y, output, h):
        return project(y[..., h].astype(float), output)

    def dot(a, b):
        return (a * b).mean(axis=(-2, -1))

    count = 0
    largest = 0.0
    means = []
    checks = []
    for net, seed in raw.groupby(["backbone", "seed"]).groups:
        pred = {
            arm: [stored(n, net, arm, seed)["pred"] for n in ("main", "innovation")]
            for arm in ("signed", "native", "unsigned")
        }
        for arm, batch in pred.items():
            for h in (0, 6):
                part = components(
                    *(
                        targets(y, "mean", h)
                        for y in [*batch, first["post"], twin["post"], twin["anchor"]]
                    )
                )
                means.append(tags.assign(backbone=net, seed=seed, arm=arm, h=h, **part))
        for out, h, ctrl in product(
            ("point", "mean", "centered", "between", "pair"),
            (0, 6),
            ("unsigned", "native"),
        ):
            pair = []
            for j, panel in enumerate([first, twin]):
                s, b, m = [
                    targets(y, out, h)
                    for y in [pred["signed"][j], pred[ctrl][j], panel["post"]]
                ]
                pair.append((s - b, 2 * m - s - b, m, s + b))
            (d, t, m, u), (dp, tp, mp, up) = pair
            direct = (
                tags.assign(
                    gain=(dot(d, t) + dot(dp, tp)) / 2,
                    conditional_mean=(dot(d, tp) + dot(dp, t)) / 2,
                    response_gain=dot(d - dp, t - tp) / 2,
                    alignment_gain=dot(d - dp, m - mp),
                    energy_cost=dot(d - dp, u - up) / 2,
                )
                .groupby(["template", "mask"])[TERMS]
                .mean()
            )
            checks.append((net, seed, out, h, ctrl, direct))
    means = (
        pd.concat(means)
        .groupby(["backbone", "arm", "h", *INDEX], as_index=False)[MOMENTS]
        .mean()
    )
    data = expand(raw, means)
    for net, seed, out, h, ctrl, direct in checks:
        pane = data[
            (data.backbone == net)
            & (data.seed == seed)
            & (data.output == out)
            & (data.h == h)
        ]
        wide = pane.pivot(index=["template", "mask"], columns="arm")
        assert wide.index.equals(direct.index)
        expected = np.column_stack(
            [wide[p][ctrl] - wide[p]["signed"] for p in ("excess", "common")]
            + [
                wide.useful["signed"] - wide.useful[ctrl],
                2 * (wide.alignment["signed"] - wide.alignment[ctrl]),
                wide.response["signed"] - wide.response[ctrl],
            ]
        )
        np.testing.assert_allclose(direct, expected, atol=2e-11, rtol=0)
        largest = max(largest, abs(direct.to_numpy() - expected).max())
        count += direct.size
    assert count == 19200
    print("Replayed", count, "template-mask-seed contrasts. Max discrepancy", largest)
    return means


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--private", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    verify_files("innovation")
    raw = csv("innovation/units.csv")
    if args.private:
        means = replay(raw)
        if args.write:
            means.to_csv(MEANS, index=False, float_format="%.16g")
        pd.testing.assert_frame_equal(means, csv(MEANS.name), rtol=0, atol=2e-11)
    table = estimates(expand(raw, csv(MEANS.name)))
    if args.write:
        table.to_csv(OUT, index=False, float_format="%.15g")
    pd.testing.assert_frame_equal(table, csv(OUT.name), atol=1e-11, rtol=0)
    print(
        table.query("control=='unsigned' and term=='response_gain'")
        .round(6)
        .to_string(index=False)
    )
    print("Verified 200 simultaneous estimates from 24 matched templates.")
