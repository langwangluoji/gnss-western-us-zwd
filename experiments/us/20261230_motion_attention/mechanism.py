"""Known-law benchmarks, gate-only fitting and local-asymptotic verification."""

import json

import numpy as np
import pandas as pd
from scipy.special import xlogy
import torch as t
from torch.nn.functional import softplus

from geometry import coordinates, restricted
from motion import evidence
from world import (
    HERE,
    OUT,
    MEAN,
    VELOCITY,
    GAPS,
    LAYOUTS,
    layout,
    blocks,
    filter_from,
    reports,
    draw,
    conditional,
    difference,
    training_cases,
    order,
    evaluation_cases,
    write_json,
    sha,
    lock,
)


def features(grid, b):
    xy = t.tensor(grid.xy, dtype=t.float32).expand(len(b.obs), -1, -1)
    return evidence(t.from_numpy(b.obs), xy)[:, 0]


def gate_training(seed):
    rows = []
    for grid, b in training_cases(seed):
        _, a, c, *_ = conditional(grid, b.obs)
        rows.append(
            (
                features(grid, b),
                t.tensor(a[:, :, 0]),
                t.tensor(c[:, :, 0]),
                t.tensor(b.target[:, :, 0] - MEAN),
            )
        )
    x, a, c, f = [t.cat(col).double() for col in zip(*rows)]
    idx = order(seed, len(x))
    w = t.zeros(3, dtype=t.float64, requires_grad=True)
    opt = t.optim.Adam([w], lr=0.02)
    for i in range(0, len(x), 32):
        j = idx[i : i + 32]
        q = 0.5 + 0.5 * t.tanh(x[j] @ softplus(w))
        pred = c[j] + q[:, None] * (a[j] - c[j])
        loss = (pred - f[j]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    if not t.isfinite(w).all():
        raise FloatingPointError("gate")
    return dict(
        seed=seed,
        examples=len(x),
        batches=len(idx) // 32,
        positive_coefficients=softplus(w).detach().tolist(),
    )


def ms(x):
    return float(np.mean(np.square(x)))


def analytic_rows(key, grid, b, params):
    name, template, geo, gap = key
    p, plus, minus, m, lin, fp, fm, fl = conditional(grid, b.obs)
    y = reports(grid, b.obs)
    co = coordinates(grid)
    z = co.transform(y)
    tmean, baseline, corr, _ = co.response(z)
    np.testing.assert_allclose(0.5 * (1 + tmean), p, atol=1e-9)
    np.testing.assert_allclose(baseline + corr, m.reshape(baseline.shape), atol=1e-8)
    total, _, kl = co.energies()
    np.testing.assert_allclose(
        total, (fl.var - 0.5 * (fp.var + fm.var)).ravel(), atol=1e-8
    )
    gate = features(grid, b).double().numpy()
    gis = {
        c["seed"]: 0.5 + 0.5 * np.tanh(gate @ c["positive_coefficients"])
        for c in params
    }
    mid = (plus + minus) * 0.5
    true = b.sign == 1
    sign = np.where((p >= 0.5)[:, None, None], plus, minus)
    oracle = np.where(true[:, None, None], plus, minus)
    zero = filter_from(*blocks(grid, np.zeros(2))).mean(y)
    ft = {
        "linear": lin,
        "posterior": m,
        "known": oracle,
        "equal": mid,
        "hard": sign,
        "reverse": 2 * mid - m,
        "static": zero,
        "wrong": 2 * mid - oracle,
    }
    for s, prob in gis.items():
        ft[f"gate{s}"] = minus + prob[:, None, None] * (plus - minus)
    tags = dict(template=template, layout=geo, mask=gap)
    diag = dict(
        **tags,
        kl=kl,
        mi_nats=np.mean(xlogy(p, 2 * p) + xlogy(1 - p, 2 * (1 - p))),
        bayes_accuracy=np.maximum(p, 1 - p).mean(),
        accuracy=np.mean(np.where(p == 0.5, 0.5, (p > 0.5) == true)),
        brier=ms(p - true),
    )
    for s, prob in gis.items():
        diag[f"accuracy{s}"] = np.mean(np.where(prob == 0.5, 0.5, (prob > 0.5) == true))
        diag[f"brier{s}"] = ms(prob - true)
    rows = []
    p = p[:, None, None]
    for op in ("point", "pair", "on_axis", "off_axis"):

        def select(x):
            if op == "pair":
                return difference(x)
            if op == "on_axis":
                return x[..., 0:2, :]
            if op == "off_axis":
                return x[..., 2:, :]
            return x

        actual = select(b.target - MEAN)
        post = select(m)
        gap_y = select(plus - minus)

        def variance(f):
            return f.dvar if op == "pair" else select(f.var)

        for h in (0, 6):
            hsel = np.s_[..., h : h + 1]
            known_var = 0.5 * (variance(fp) + variance(fm))
            amb = (p * (1 - p) * gap_y**2)[hsel].mean()
            know = known_var[hsel].mean()
            base = variance(fl)[hsel].mean()
            row = dict(
                **tags,
                output=op,
                h=h,
                known_var=know,
                ambiguous=amb,
                posterior_risk=know + amb,
                linear_risk=base,
                total=base - know,
                expert_separation=ms(gap_y[hsel]),
                gain=ms((select(lin) - post)[hsel]),
            )
            for k, pred in ft.items():
                row[k + "_excess"] = ms((select(pred) - post)[hsel])
                row[k + "_latent"] = ms((select(pred) - actual)[hsel])
            for s, prob in gis.items():
                expr = (prob[:, None, None] - p) * gap_y
                np.testing.assert_allclose(
                    ms(expr[hsel]), row[f"gate{s}_excess"], atol=1e-10
                )
            rows.append(row)
    plug = []
    if template < 204:
        for i in range(16):
            v = VELOCITY * tmean[i]
            fit = filter_from(*blocks(grid, v)).mean(y[i : i + 1])
            for h in (0, 6):
                r = dict(**tags, episode=i, h=h)
                for k, val in dict(
                    velocity=fit[0], hard=sign[i], equal=mid[i], linear=lin[i]
                ).items():
                    r[k] = ms(val[:, h] - m[i, :, h])
                plug.append(r)
    return rows, diag, plug


def limit_check():
    records = []
    for template in range(200, 208):
        for gap in GAPS:
            for width in (0.01, 0.005, 0.0025, 0.00125):
                grid = layout(template, "open", gap, width=width)
                co = coordinates(grid)
                total, leading, kl = co.energies()
                n = 4096
                # Sample whitened observations directly, avoiding measurement
                # quantization and cancellation in the tiny-aperture regime.
                noise = np.random.default_rng([7702, template]).normal(
                    size=(n, len(co.a))
                )
                z = np.concatenate(
                    [
                        a @ np.linalg.cholesky(np.eye(len(co.a)) + s * co.a).T
                        for s, a in zip([1, -1], np.split(noise, 2))
                    ]
                )
                _, _, gain, cubic = co.response(z)
                cur = np.arange(14, 56, 7)
                records.append(
                    dict(
                        template=template,
                        mask=gap,
                        width=width,
                        kl=kl,
                        known_gain=total[cur].mean(),
                        observable=ms(gain[:, cur]),
                        wick=leading[cur].mean(),
                        sample_cubic=ms(cubic[:, cur]),
                        remainder=ms(gain[:, cur] - cubic[:, cur]),
                        operator_norm=np.abs(np.linalg.eigvalsh(co.a)).max(),
                    )
                )
    return records


def controls():
    value = []
    for k in range(200, 208):
        for geo in LAYOUTS:
            for mask in GAPS:
                grid = layout(k, geo, mask)
                for sign in (-1, 1):
                    for r in restricted(grid, sign):
                        value.append(
                            dict(template=k, layout=geo, mask=mask, sign=sign, **r)
                        )
    blind = []
    for k in range(200, 224):
        for gap in ("now", "single"):
            grid = layout(k, "open", gap)
            b = draw(grid, [80061, k], 128)
            p, a, c, m, lin, *_ = conditional(grid, b.obs)
            np.testing.assert_allclose(p, 0.5, atol=1.0e-10)
            np.testing.assert_allclose(m, lin, atol=1.0e-8)
            for h in (0, 6):
                blind.append(
                    dict(
                        template=k,
                        mask=gap,
                        h=h,
                        observations=grid.mask.sum(),
                        ambiguity=0.25 * ms((a - c)[:, :, h]),
                        gain=ms((m - lin)[:, :, h]),
                    )
                )
    return value, blind


def main():
    t.set_num_threads(1)
    dest = HERE / "mechanism"
    dest.mkdir(exist_ok=True)
    sources = {
        p: sha(HERE / p)
        for p in (
            "protocol.json",
            "architecture.json",
            "world.py",
            "motion.py",
            "geometry.py",
            "mechanism.py",
        )
    }
    lock(OUT / "mechanism" / "sources.json", sources)
    params = [gate_training(s) for s in (17, 42)]
    write_json(dest / "gate.json", params)
    rows, diags, plug = [], [], []
    for key, grid, b, v, tau in evaluation_cases():
        r, d, k = analytic_rows(key, grid, b, params)
        rows.extend(r)
        diags.append(d)
        plug.extend(k)
    restrictions, blind = controls()
    tables = dict(
        templates=rows,
        evidence=diags,
        plug=plug,
        restricted=restrictions,
        blind=blind,
        limit=limit_check(),
    )
    for name, values in tables.items():
        df = pd.DataFrame(values)
        if not np.isfinite(df.select_dtypes("number")).all().all():
            raise ArithmeticError(name)
        df.to_csv(
            OUT / "mechanism" / (name + ".csv"), index=False, float_format="%.14g"
        )
        group = dict(
            templates=["layout", "mask", "output", "h"],
            evidence=["layout", "mask"],
            plug=["layout", "mask", "h"],
            restricted=["layout", "mask"],
            blind=["mask", "h"],
            limit=["width"],
        )[name]
        frame = df.drop(
            columns=["template", "episode", "sign", "target"], errors="ignore"
        )
        agg = frame.groupby(group).mean(numeric_only=True)
        if name == "restricted":
            agg["kkt"] = frame.groupby(group).kkt.max()
        agg.to_csv(dest / (name + ".csv"), float_format="%.12g")
    scores = (
        pd.DataFrame(rows).query("h==0 and output=='point'").mean(numeric_only=True)
    )
    recovery = {
        str(s): 1 - scores[f"gate{s}_excess"] / scores.equal_excess for s in (17, 42)
    }
    payload = dict(
        sources=sources,
        gate_recovery=recovery,
        may_transfer_by_gate=all(v >= 0.1 for v in recovery.values()),
        raw={n: sha(OUT / "mechanism" / (n + ".csv")) for n in tables},
        published={n: sha(dest / (n + ".csv")) for n in tables},
        gate=sha(dest / "gate.json"),
        n_trajectories_per_layout=24 * 128,
        n_templates=24,
        limit_draws_per_template=4096,
    )
    write_json(dest / "manifest.json", payload)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
