"""Frozen sensitivity experiments. Run geometry in the base NumPy environment.

Run 'check', 'network --seed 17' and 'network --seed 42' with PyTorch on CPU.
Probe predictions and private summaries are kept outside the source tree.
"""

import argparse
from time import monotonic
import numpy as np
import pandas as pd

from domain import HERE, STORE, WORK, inputs, digest, dump, read, table
from catalog import PRED, SEEDS
from geostatistics import FILE, spatial_inputs, kriging
from thinning import arrays, open_plan
import response_modes as rm

OUT = STORE / "response_modes"
GEOM = ("kriging", "idw")
MODELS = ("continued", "motion_zero", "111", "101", "still", "attention")
ORDER = ("continued", "111", "101", "still", "attention", "motion_zero", *GEOM)
PLAN = HERE / "response_plan.json"
AUDIT = HERE / "probe_audit.json"


def orders(seed):
    file = STORE / f"probes/diagnostic_{seed}.npz"
    d = read(AUDIT)
    assert digest(file) == d["results"][str(seed)]["data"]
    with np.load(file) as a:
        idx = a["ix"]
        choice = a["chosen"]
        ref = a["summary"].astype(float)
        raw = a["readout"][np.arange(len(idx))[:, None], choice].reshape(
            -1, 7, len(d["query_variables"])
        )
    rows = np.column_stack((np.repeat(idx, choice.shape[1]), choice.ravel()))
    ix = [d["query_variables"].index(k) for k in ("shift_x", "shift_y")]
    v = -raw[:, 6][:, ix].astype(float) / 6.0
    assert (
        len(v) == len(rows) == len(ref) == 1608
        and np.linalg.norm(v, axis=1).max() < 65.0001
    )
    return rows, v, ref


def locations(name, seed):
    output = OUT / f"{name}_{seed}.npz"
    return output, output.with_suffix(".json")


def record(name, seed):
    paths = [
        PLAN,
        AUDIT,
        HERE / "response_modes.py",
        HERE / "response_probe.py",
        HERE / "domain.py",
        STORE / "references.npz",
    ]
    if name in GEOM:
        paths.extend([HERE / "geostatistics.py", FILE])
    else:
        paths.extend(
            [
                HERE / k
                for k in ("predict.py", "jacobian.py", "motion.py", "inductive.py")
            ]
        )
        paths.append(WORK / "core" / "wet_field.py")
        p = PRED / f"{name}_{seed}.npz"
        assert digest(p) == read(p.with_suffix(".json"))["data"]
        paths.append(p)
    return dict(model=name, seed=seed, sources={k.name: digest(k) for k in paths})


def joined(pieces):
    out = {k: np.concatenate([v[k] for v in pieces], 0) for k in pieces[0]}
    assert all(np.isfinite(x).all() for x in out.values())
    return out


def save(name, seed, payload, rows, extra):
    dest, log = locations(name, seed)
    h = arrays(dest, rows=rows, **payload)
    dump(log, dict(**record(name, seed), hash=h, **extra))


def verify(name, seed):
    file, log = locations(name, seed)
    info = read(log)
    assert info["hash"] == digest(file)
    assert all(info[k] == v for k, v in record(name, seed).items())
    return info


def analytic(data, rows):
    g = data["g"].astype(float)
    q = data["q"].astype(float)
    idx, query = rows.T
    x = data["z"][data["ts"][idx] - int(data["start"])].astype(float)
    valid = np.isfinite(x)
    cov, dx, _, lift = spatial_inputs(g, q)
    w = valid / (dx[query] ** 2 + 25.0)
    grads = {"idw": w / w.sum(1)[:, None] * lift[query], "kriging": np.zeros_like(w)}
    for t in np.unique(idx):
        selected = np.flatnonzero(idx == t)
        lookup = query[selected]
        i, a = kriging(cov, dx[lookup], valid[selected[0]])
        grads["kriging"][selected[:, None], i] = a * np.take_along_axis(
            lift[lookup], i, 1
        )
    with np.load(FILE) as f:
        for name, j in grads.items():
            true = f[name][idx, query]
            np.testing.assert_allclose(
                np.sum(j * np.nan_to_num(x), axis=1), true, rtol=1e-11, atol=1e-9
            )
            assert not j[~valid].any()
    return grads


def geometry_run(data):
    g = data["g"].astype(float)
    mat = rm.angular(g)
    for seed in SEEDS:
        rows, v, _ = orders(seed)
        jac = analytic(data, rows)
        for key, x in jac.items():
            packets = []
            for i in range(0, len(rows), 24):
                s = slice(i, i + 24)
                j = np.repeat(x[s, None, :, None], 2, 1)
                q = data["q"][rows[s, 1]]
                packets.append(rm.compute(j, g, q, v[s], mat))
            out = joined(packets)
            np.testing.assert_allclose(
                out["isotropic"][:, :, 1, -1, -1, 0], 1.0, atol=1.0e-11, rtol=0
            )
            save(key, seed, out, rows, dict(analytic=True))
            print("checked", key, seed, flush=True)


def model_batch(net, features, v, check):
    import torch as t

    x, g, q, active, h = features
    x.requires_grad_(True)
    y = net(x, g, q, active, h)[0][:, 0, list(rm.LEAD)] * 45 + 80
    j = t.stack(
        [t.autograd.grad(y[:, i].sum(), x, retain_graph=i == 0)[0] for i in range(2)], 1
    )
    assert j.isfinite().all()
    assert j.masked_select(~x[:, None].isfinite()).count_nonzero() == 0
    err = 0.0
    if check:
        with t.no_grad():
            xy, _ = rm.geometry(g[0].numpy(), q[:, 0].numpy())
            k, w = rm.wave_vectors(v)
            phase = (k[:, 2, 0, None] * xy).sum(-1)[..., None] + w[
                :, 2, None, None
            ] * np.arange(336, -1, -1)
            rng = np.random.default_rng(26122026)
            for vec in (rng.choice([-1.0, 1.0], x.shape), np.cos(phase), np.sin(phase)):
                d = t.as_tensor(vec, dtype=x.dtype) * x.isfinite()

                def shift(sign):
                    return (
                        net(x + sign * 0.025 * d, g, q, active, h)[0][
                            :, 0, list(rm.LEAD)
                        ]
                        * 45.0
                    )

                estimate = (shift(1.0) - shift(-1.0)) / 0.05
                direct = (j * d[:, None]).sum((-1, -2))
                err = max(err, float((estimate - direct).abs().max()))
    return y.detach().numpy(), j.double().numpy(), err


def network(data, name, seed, check=False):
    import torch as t
    from predict import load
    from motion import zero
    from jacobian import batch

    file, log = locations(name, seed)
    if log.exists() and not check:
        verify(name, seed)
        return
    t.set_num_threads(2)
    tic = monotonic()
    rows, v, ref = orders(seed)
    net, sha = load("continued" if name == "motion_zero" else name, seed, "cpu")
    net.requires_grad_(False)
    if name == "motion_zero":
        net.velocity.register_forward_hook(zero)
    with np.load(PRED / f"{name}_{seed}.npz") as packet:
        issued = packet["p"][rows[:, 0], rows[:, 1]][:, list(rm.LEAD)]
    g = data["g"].astype(float)
    mat = rm.angular(g)
    all_cases = np.arange(len(rows))
    if check:
        all_cases = all_cases[::397][:4]
    packets = []
    errors = []
    finite = 0.0
    for start in range(0, len(all_cases), 4):
        take = all_cases[start : start + 4]
        part = rows[take]
        features = batch(data, part)
        est, j, delta = model_batch(net, features, v[take], check or start == 0)
        finite = max(finite, delta)
        errors.append(np.abs(est - issued[take]))
        packets.append(rm.compute(j, g, data["q"][part[:, 1]], v[take], mat))
        if (start + 4) % 240 == 0:
            print(
                "response",
                name,
                seed,
                start + 4,
                round(monotonic() - tic, 1),
                flush=True,
            )
    output = joined(packets)
    dev = np.concatenate(errors)
    audit = dict(
        mean_abs_mm=float(dev.mean()),
        maximum_mm=float(dev.max()),
        central=finite,
        weights=sha,
        version=str(t.__version__),
    )
    if name == "continued":
        prev = ref[all_cases]
        gap = np.abs(output["profile"][:, :, 0, 0] - prev[:, :, 0])
        audit.update(
            mean_absolute_mass_gap=float(gap.mean()),
            max_absolute_mass_gap=float(gap.max()),
            mean_signed_gap=float(np.abs(output["signed"] - prev[:, :, 1]).mean()),
        )
    print(name, seed, audit, flush=True)
    assert finite < 0.06 and dev.mean() < 0.05
    if not check:
        save(name, seed, output, rows, audit)
    del net


def summarize():
    rows, tests = [], []
    for name in ORDER:
        for seed in SEEDS:
            file, log = locations(name, seed)
            info = verify(name, seed)
            tests.append(
                dict(
                    model=name,
                    seed=seed,
                    record=digest(log),
                    **{
                        k: v
                        for k, v in info.items()
                        if k not in ("sources", "model", "seed")
                    },
                )
            )
            order = orders(seed)[0]
            with np.load(file) as p:
                np.testing.assert_array_equal(order, p["rows"])
                signed, noise, iso, adv = [
                    p[k] for k in ("signed", "profile", "isotropic", "aligned")
                ]
            for t, lead in enumerate(rm.LEAD):

                def add(panel, key, value, **other):
                    v = np.asarray(value)
                    assert v.shape == (len(order),) and np.isfinite(v).all()
                    lo, med, hi = np.quantile(v, [0.1, 0.5, 0.9])
                    rows.append(
                        dict(
                            model=name,
                            seed=seed,
                            lead=lead,
                            panel=panel,
                            metric=key,
                            n=len(v),
                            mean=v.mean(),
                            p10=lo,
                            median=med,
                            p90=hi,
                            **other,
                        )
                    )

                add("noise", "signed", signed[:, t], mode="uniform")
                for k, mode in enumerate(rm.NOISE):
                    for a, measure in enumerate(rm.METRICS):
                        add("noise", measure, noise[:, t, k, a], mode=mode)
                for u, lift in enumerate(rm.SCALE):
                    for x, key in enumerate(rm.COMPONENTS):
                        for h, period in enumerate(rm.PERIOD):
                            for i, wave in enumerate(rm.WAVE):
                                add(
                                    "isotropic",
                                    key,
                                    iso[:, t, u, h, i, x],
                                    mode=lift,
                                    period=period,
                                    wavelength=wave,
                                )
                        for h, wave in enumerate(rm.MOVING):
                            for i, direction in enumerate(rm.ALIGN):
                                add(
                                    "motion",
                                    key,
                                    adv[:, t, u, h, i, x],
                                    mode=lift,
                                    direction=direction,
                                    wavelength=wave,
                                )
    data = pd.DataFrame(rows)
    table(HERE / "response_checks.csv", pd.DataFrame(tests))
    for panel, fields in (
        ("noise", []),
        ("isotropic", ["period", "wavelength"]),
        ("motion", ["direction", "wavelength"]),
    ):
        key = ["model", "lead", "mode", *fields, "metric"]
        tab = data[data.panel == panel]
        vals = tab[key + ["seed", "n", "mean", "p10", "median", "p90"]]
        assert vals[key].notna().all().all() and vals.groupby(key).size().eq(2).all()
        avg = vals.groupby(key, sort=False, as_index=False)[
            ["n", "mean", "p10", "median", "p90"]
        ].mean()
        table(HERE / f"response_{panel}_fits.csv", vals)
        table(HERE / f"response_{panel}.csv", avg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=["geometry", "check", "network", "summary"])
    parser.add_argument("--seed", type=int, choices=SEEDS)
    opt = parser.parse_args()
    open_plan()
    data = inputs()
    if opt.job == "geometry":
        geometry_run(data)
    elif opt.job == "summary":
        summarize()
    else:
        if opt.job == "network" and opt.seed is None:
            raise ValueError("Specify --seed")
        for tag in MODELS:
            network(data, tag, opt.seed or 17, opt.job == "check")
