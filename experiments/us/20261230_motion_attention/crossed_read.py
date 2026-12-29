"""Cross two frozen spatial readouts with several direction gates, with no fitting."""

import argparse
import json
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.linalg import cholesky, solve_triangular

from conditional_replay import load
from cubic import right
from matched_field import matched_cases
from mechanism import features
from predict_motion import PRED, stored
from training_moments import estimated_blocks, verify_or_write
from world import HERE, GAPS, MEAN, layout, sha

DEST = HERE / "crossed"
FILES = (
    "crossed_design.json",
    "crossed_read.py",
    "training_moments.py",
    "world.py",
    "motion.py",
    "conditional_replay.py",
    "predict_motion.py",
    "matched_field.py",
    "mechanism.py",
    "innovation/manifest.json",
    "innovation/units.csv",
    "matched/manifest.json",
    "moments/estimates.csv",
    "mechanism/gate.json",
    "synthetic/manifest.json",
)
KEYS = ["backbone", "read", "gate", "output", "h", "mask"]
STATS = [
    "information",
    "response",
    "alignment",
    "useful",
    "excess",
    "read_component",
    "gate_component",
    "interaction",
]
BACKBONES = ("attention", "111")


def sign_blocks(g, r, sign):
    x, y = g.locations()

    def k(v, w):
        dx, dy, dt = np.moveaxis(v[:, None] - w[None, :], -1, 0)
        d = np.hypot(dx - 18 * sign * dt, dy) * (np.sqrt(3) / r.length)
        return r.variance * (1 + d) * np.exp(-d - np.abs(dt) / r.lifetime)

    c = k(x, x)
    c.flat[:: len(c) + 1] += r.noise_variance
    return c, k(y, x)


def gate_value(c1, c2, y):
    def log(c):
        root = cholesky(c, lower=True)
        u = solve_triangular(root, y.T, lower=True)
        return -0.5 * (u * u).sum(0) - np.log(root.diagonal()).sum()

    return np.tanh(0.5 * (log(c1) - log(c2)))


def statistical(g, raw, r, shared=None):
    """Read unknown reports using only the estimated scalars and the known kernel family."""
    cs, bs = zip(*(sign_blocks(g, r, i) for i in (1, -1)), strict=True)
    c, b = estimated_blocks(g, r)
    np.testing.assert_allclose(c, sum(cs) / 2, atol=1e-10)
    np.testing.assert_allclose(b, sum(bs) / 2, atol=1e-10)
    y = raw[:, g.mask].astype(float) - r.mean

    def read(w):
        return (r.mean - MEAN + y @ w.T).reshape(len(y), 8, 7)

    plus, minus = [read(right(bb, cc)) for bb, cc in zip(bs, cs, strict=True)]
    out = dict(
        a=(plus + minus) / 2,
        b=(plus - minus) / 2,
        linear=read(right(b, c)),
        full=gate_value(*cs, y)[:, None, None],
    )
    if shared is not None:
        out["shared"] = gate_value(*(s[shared][:, shared] for s in cs), y[:, shared])[
            :, None, None
        ]
    return out


def effects(a, b, g, m):
    """The first axis enumerates the original and its conditional twin."""
    pred = a + g * b
    dr = a[0] - a[1] + g.mean(0) * (b[0] - b[1])
    dg = (g[0] - g[1]) * b.mean(0)
    np.testing.assert_allclose(pred[0] - pred[1], dr + dg, atol=1e-10)
    result = []
    for output in ("point", "pair"):

        def op(t):
            return t if output == "point" else t[..., ::2, :] - t[..., 1::2, :]

        def avg(x):
            return x.mean((0, 1))

        r, s, dm = [op(t) for t in (dr, dg, m[0] - m[1])]
        err = op(pred - m)
        d = r + s
        read = avg(r * dm - 0.5 * r * r)
        gate = avg(s * dm - 0.5 * s * s)
        inter = -avg(r * s)
        arrays = dict(
            information=avg(0.5 * dm * dm),
            response=avg(0.5 * d * d),
            alignment=avg(0.5 * d * dm),
            useful=avg(d * dm - 0.5 * d * d),
            excess=(err * err).mean((0, 1, 2)),
            read_component=read,
            gate_component=gate,
            interaction=inter,
        )
        np.testing.assert_allclose(read + gate + inter, arrays["useful"], atol=1.0e-10)
        np.testing.assert_allclose(
            arrays["information"] - arrays["useful"],
            0.5 * avg((d - dm) ** 2),
            atol=1.0e-10,
        )
        for h in (0, 6):
            result.append(
                dict(output=output, h=h) | {k: v[h] for k, v in arrays.items()}
            )
    return result


def parameters():
    return list(
        pd.read_csv(HERE / "moments/estimates.csv")
        .query("law=='M' and status=='ok'")
        .itertuples()
    )


def archive(seed, backbone):
    tag = f"{backbone}_signed_{seed}"
    hashes = json.loads((HERE / "innovation/manifest.json").read_bytes())["metadata"]
    assert sha(PRED / "innovation" / (tag + ".json")) == hashes[tag]
    raw = [stored(name, backbone, "signed", seed) for name in ("main", "innovation")]
    return {k: np.stack([x[k] for x in raw]) for k in ("pred", "odd", "unit", "gate")}


def paired():
    keys, main, twin = load()
    coefs = {
        i["seed"]: np.asarray(i["positive_coefficients"])
        for i in json.loads((HERE / "mechanism/gate.json").read_bytes())
    }
    rows = []
    for r in parameters():
        nets = {b: archive(r.seed, b) for b in BACKBONES}
        for j, (_, template, geo, mask) in enumerate(keys):
            g = layout(template, geo, mask)
            shared = layout(template, geo, GAPS[1 - GAPS.index(mask)]).mask[g.mask]
            y = np.concatenate([main["obs"][j], twin["obs"][j]])
            parts = statistical(g, y, r, shared)
            parts["lag"] = np.tanh(
                features(g, SimpleNamespace(obs=y)).numpy() @ coefs[r.seed]
            )[:, None, None]
            x = {k: v.reshape(2, 128, *v.shape[1:]) for k, v in parts.items()}
            np.testing.assert_allclose(x["shared"][0], x["shared"][1], atol=1e-10)
            np.testing.assert_allclose(
                x["lag"][0, :, 0, 0],
                2 * main["gate"][j, :, list(coefs).index(r.seed)] - 1,
                atol=3e-6,
            )
            m = np.stack([main["post"][j], twin["post"][j]])
            gate = {k: x[k] for k in ("full", "shared", "lag")}
            gate["zero"] = np.zeros_like(x["full"])
            rec = dict(template=template, layout=geo, mask=mask, seed=r.seed)

            def add(backbone, read, name, a, b, gv):
                tags = rec | dict(backbone=backbone, read=read, gate=name)
                rows.extend(tags | v for v in effects(a, b, gv, m))

            add(
                "both",
                "linear",
                "none",
                x["linear"],
                np.zeros_like(x["linear"]),
                gate["zero"],
            )
            for name, gv in gate.items():
                add("both", "covariance", name, x["a"], x["b"], gv)
            for backbone, net in nets.items():
                z = {k: v[:, j].astype(float) for k, v in net.items()}
                learned = z["gate"][..., None]
                product = learned * z["unit"]
                np.testing.assert_allclose(z["odd"], product, rtol=2.0e-6, atol=1.0e-5)
                # Remove the product in double precision, preserving the stored
                # prediction exactly when its original gate is restored.
                a = z["pred"] - product
                for name, gv in (gate | dict(network=learned)).items():
                    add(backbone, "network", name, a, z["unit"], gv)
                add(backbone, "covariance", "network", x["a"], x["b"], learned)
        print("replayed paired components for seed", r.seed, flush=True)
    data = pd.DataFrame(rows)
    assert len(data) == 192 * 2 * 17 * 4
    assert data.query("gate=='shared'").gate_component.abs().max() < 1e-9
    units = data.groupby(KEYS + ["seed", "template"], as_index=False)[STATS].mean()
    check_units(units)
    return units


def check_units(units):
    orig = pd.read_csv(HERE / "innovation/units.csv").query("arm=='signed'")
    net = units.query("gate=='network' and read=='network'")
    pair = orig.merge(
        net,
        on=["backbone", "seed", "output", "h", "mask", "template"],
        validate="one_to_one",
    )
    assert len(pair) == len(orig) == len(net) == 768
    for label in STATS[:5]:
        np.testing.assert_allclose(
            pair[label + "_x"], pair[label + "_y"], rtol=1e-10, atol=1e-10
        )
    np.testing.assert_allclose(
        units.useful, 2 * units.alignment - units.response, atol=1e-10
    )
    np.testing.assert_allclose(
        units.useful,
        units.read_component + units.gate_component + units.interaction,
        atol=1e-10,
    )
    assert units.information.min() > 0
    assert (units.useful <= units.information + 1e-10).all()


def summary(units):
    ix = np.random.default_rng(811091).integers(0, 24, size=(4096, 24))
    rows = []
    for key, v in units.groupby(KEYS):
        t = v.groupby("template")[STATS].mean()
        assert list(t.index) == list(range(200, 224)) and len(v) == 48
        arr = t.to_numpy()
        pooled = pd.DataFrame(np.vstack([arr.mean(0), arr[ix].mean(1)]), columns=STATS)
        pooled["fraction"] = pooled.useful / pooled.information
        rec = dict(zip(KEYS, key)) | pooled.iloc[0].to_dict()
        for x in ("fraction", "excess"):
            rec[x + "_lo"], rec[x + "_hi"] = np.quantile(
                pooled[x].values[1:], [0.025, 0.975]
            )
        rows.append(rec)
    return pd.DataFrame(rows)


def misspecification():
    rows = []
    est = parameters()
    for (template, geo, mask), g, cases in matched_cases():
        for law, (batch, post, _) in zip(("M", "G"), cases, strict=True):
            for r in est:
                out = statistical(g, batch.obs, r)
                net = out["a"] + out["full"] * out["b"]
                for name in ("point", "pair"):

                    def convert(x):
                        z = x - post
                        return z if name == "point" else z[:, ::2] - z[:, 1::2]

                    for h in (0, 6):
                        mix, linear = [
                            np.mean(convert(t)[..., h] ** 2)
                            for t in (net, out["linear"])
                        ]
                        rows.append(
                            dict(
                                template=template,
                                layout=geo,
                                mask=mask,
                                law=law,
                                seed=r.seed,
                                output=name,
                                h=h,
                                mixture=mix,
                                linear=linear,
                                delta=mix - linear,
                            )
                        )
    return (
        pd.DataFrame(rows)
        .groupby(["template", "law", "seed", "output", "h"], as_index=False)[
            ["mixture", "linear", "delta"]
        ]
        .mean()
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    p.add_argument(
        "--tables",
        action="store_true",
        help="Verify aggregate tables without private inference files",
    )
    a = p.parse_args()
    if a.tables:
        units = pd.read_csv(DEST / "units.csv", dtype=dict(backbone=str))
        check_units(units)
        miss = pd.read_csv(DEST / "law_units.csv")
    else:
        units = paired()
        miss = misspecification()
    stats = summary(units)
    means = miss.groupby(["law", "output", "h"], as_index=False)[
        ["mixture", "linear", "delta"]
    ].mean()
    assert len(miss) == 384
    np.testing.assert_allclose(miss.delta, miss.mixture - miss.linear, atol=1.0e-10)
    print(
        stats.query("output=='point' and h==0")[
            ["backbone", "read", "gate", "mask", "fraction", "excess"]
        ]
        .round(5)
        .to_string(index=False)
    )
    print(means.round(6).to_string(index=False))
    verify_or_write(
        DEST,
        FILES,
        {
            "units.csv": units,
            "means.csv": stats,
            "law_units.csv": miss,
            "law_means.csv": means,
        },
        a.verify or a.tables,
        "Post hoc frozen diagnostic. Structural covariance assumptions for the statistical read and gate. "
        "The trained read includes its native path. No neural inference, training or real observations.",
    )


if __name__ == "__main__":
    main()
