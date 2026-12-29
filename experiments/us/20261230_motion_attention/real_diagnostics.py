"""Replay the original 2019 panel and audit the terminal mean components."""

from unittest.mock import patch
import numpy as np
import pandas as pd

from motion import Joint
from axis_labels import comparison
from transfer import DESIGN, bind, make_arm
from world import HERE, PRIOR, OUT, sha, write_json
from verify_real import inputs, close

# motion already placed the fixed 29 December package on sys.path
import calibration as cal
import joint_diagnostic as joint
import real_models

DEST = HERE / "real_diagnostics"
GROUPS = {"all": None, "agree": 1, "intermediate": 0, "oppose": -1}


def macro(e):
    n = np.isfinite(e).sum(0)
    keep = n > 0
    return int(keep.sum()), np.sqrt((np.nansum(e**2, 0)[keep] / n[keep])).mean()


def subsets(e, group):
    valid = np.isfinite(e)
    for label, code in GROUPS.items():
        mask = valid if code is None else valid & (group == code)
        yield label, mask


def intervene(err, p, q, group):
    """p is projected odd, q projected even. All inputs refer to one layout and lead."""
    assert err.ndim == 2 and err.shape == p.shape == q.shape == group.shape
    for label, mask in subsets(err, group):
        z, x = err[mask], p[mask]
        n, original = macro(np.where(mask, err, np.nan))
        b = np.mean(x * x)
        a = np.mean((x - z) * x)
        for action, d in (
            ("no_odd", -p),
            ("reverse", -2 * p),
            ("no_even", -q),
            ("no_both", -p - q),
        ):
            u = d[mask]
            delta = np.mean((z + u) ** 2 - z * z)
            if action == "no_odd":
                close(delta, 2 * a - b, 1e-10)
            if action == "reverse":
                close(delta, 4 * a, 1e-10)
            sites, after = macro(np.where(mask, err + d, np.nan))
            assert sites == n
            yield dict(
                group=label,
                action=action,
                n=len(z),
                sites=n,
                original=original,
                after=after,
                macro_delta_mm=after - original,
                mean_abs_mm=np.mean(abs(u)),
                rms_mm=np.sqrt(np.mean(u**2)),
                mse_delta_mm2=delta,
                odd_energy_mm2=b,
                odd_alignment_mm2=a,
            )


def decompose(u, s, group):
    """Each tuple is (error, odd, even) on the same panel."""
    eu, pu, qu = u
    es, ps, qs = s
    assert (np.isfinite(eu) == np.isfinite(es)).all()
    for label, mask in subsets(es, group):
        a, b = es[mask], eu[mask]
        odd = (ps - pu)[mask]
        even = (qs - qu)[mask]
        rest = a - b - odd - even
        parts = [np.mean((a + b) * z) for z in (odd, even, rest)]
        delta = np.mean(a * a - b * b)
        close(sum(parts), delta, 1e-10)
        yield dict(
            group=label,
            n=len(a),
            mse_delta_mm2=delta,
            odd=parts[0],
            even=parts[1],
            rest=parts[2],
            rms_change_mm=np.sqrt(np.mean((a - b) ** 2)),
        )


def replay(r, name, seed):
    captured = {k: [] for k in ("gate", "even", "odd")}
    coeff = {}

    def capture(net, args):
        assert not net.training
        if isinstance(net, Joint):
            branch = net.motion
            branch.capture = True
        mu, _, (sd, rho, f) = net(*args)
        if isinstance(net, Joint):
            for key, values in captured.items():
                values.append(getattr(branch, key).cpu().numpy())
            test = (branch.gate[..., None] * branch.unit).mean(2)
            r.t.testing.assert_close(test, branch.odd, rtol=2e-5, atol=2e-7)
            if not coeff:
                c = r.t.nn.functional.softplus(branch.coef).cpu().numpy()
                coeff.update(
                    {f"w{lag}": float(v) for lag, v in zip((1, 3, 6), c, strict=True)}
                )
                for j, tag in enumerate(("alpha", "beta")):
                    coeff.update(
                        {
                            f"{tag}{h}": float(v)
                            for h, v in enumerate(branch.projection[j])
                        }
                    )
        memory.append(rho.cpu().numpy())
        factors.append(f[..., [0, 6], :].cpu().numpy())
        return mu * 45 + 80, sd

    memory, factors = [], []
    with (
        patch.object(real_models, "make_arm", make_arm),
        patch.object(cal, "predict", capture),
    ):
        err, scale = cal.evaluate(r, name, seed)
    rho = np.concatenate(memory).reshape(err.shape).astype(float)
    f = np.concatenate(factors).reshape(*err.shape[:-1], 2, 16).astype(float)
    assert np.isfinite(rho).all() and abs(rho).max() < 1
    assert np.isfinite(f).all() and np.max((f * f).sum(-1)) < 0.901
    extras = {}
    if coeff:
        assert len(coeff) == 17
        for key, values in captured.items():
            a = np.concatenate(values).reshape(*err.shape[:-1], -1).astype(float)
            assert np.isfinite(a).all() and a.shape[-1] == (2 if key == "gate" else 7)
            extras[key] = a if key == "gate" else 45 * a
    return (err.astype(float), scale, rho, f), extras, coeff


def validate(r):
    manifest, data = inputs()
    schedules = r.verify_replay()
    ref = r.read(HERE / "reference/manifest.json")
    assert sha(OUT / "ref_agreement.npy") == ref["agreement"]
    group = np.load(OUT / "ref_agreement.npy", allow_pickle=False)
    assert group.shape == (3, 180, 223) and set(np.unique(group)) == {-1, 0, 1}
    assert manifest["replay"] == sha(r.REPLAY)
    obs = r.j.obs
    names = [str(k) for k in obs.layouts if len(obs.sp["layouts"][k]) == 182]
    assert names == ref["layouts"]
    for label, record in manifest["receipts"].items():
        folder = cal.folder(r, record["arm"], record["seed"])
        assert folder.name == label
        rec = r.validate_archive(folder, 26000, sha(folder.parent / "lock.json"))
        assert all(rec[k] == v for k, v in record.items())
        if "schedule" in record:
            assert schedules[rec["seed"]] == rec["schedule"]
    return names, group, data


def validate_output(tables, raw):
    for name, old, keys in [
        ("marginals", "calibration_results/marginals.csv", ["model", "seed", "period"]),
        ("differences", "joint_results/differences.csv", ["model", "contrast", "law"]),
    ]:
        a, b = pd.DataFrame(tables[name]), pd.read_csv(PRIOR / old)

        def native(df):
            x = df[df.model.isin(DESIGN["models"][:2])].copy()
            if "seed" in x:
                x["seed"] = x.seed.astype(str)
            return x.set_index(keys).sort_index()

        a, b = native(a), native(b)
        assert a.index.equals(b.index)
        close(a[b.columns], b, 1e-10)
    d = pd.DataFrame(tables["differences"])
    s = d.query("contrast=='near0' and law=='native'").set_index("model")
    p = (
        raw["contrast_pairs"]
        .query("seed==0 and scale=='raw' and layout=='pooled' and hi==25")
        .set_index("model")
    )
    close(s.rmse_mm, p.loc[s.index].rmse)
    c = pd.DataFrame(tables["actions"])
    detail = raw["detail"].query("density==20").set_index(["model", "seed", "layout"])
    for h, field in ((0, "now"), (6, "h6")):
        b = c.query("h==@h and group=='all' and action=='no_odd'").set_index(
            ["model", "seed", "layout"]
        )
        assert len(b) == 12
        close(b.original, detail.loc[b.index, field])


def generate(r, names, group):
    tables = {
        key: []
        for key in (
            "marginals",
            "reliability",
            "differences",
            "coefficients",
            "actions",
            "changes",
            "orientation",
        )
    }
    pending = {}
    panel = None
    for model in DESIGN["models"]:
        members = []
        for seed in DESIGN["seeds"]:
            values, c, params = replay(r, model, seed)
            members.append(values)
            e = values[0]
            if panel is None:
                panel = joint.panel(r, e[0])
            if not params:
                continue
            tables["coefficients"].append(
                dict(
                    model=model,
                    seed=seed,
                    **params,
                    gate_abs=np.mean(abs(c["gate"])),
                    gate_rms=np.sqrt(np.mean(c["gate"] ** 2)),
                )
            )
            for i, layout in enumerate(names):
                for h in (0, 6):
                    key = (model.split("_")[0], seed, i, h)
                    term = tuple(v[i, ..., h] for v in (e, c["odd"], c["even"]))
                    if model.endswith("_U"):
                        pending[key] = term
                        continue
                    info = dict(model=model, seed=seed, layout=layout, h=h)
                    tables["orientation"].append(
                        {**info, **comparison(*pending[key][:2], *term[:2])}
                    )
                    tables["actions"].extend(
                        {**info, **row} for row in intervene(*term, group[i])
                    )
                    tables["changes"].extend(
                        {**info, **row}
                        for row in decompose(pending.pop(key), term, group[i])
                    )
        e, s, rho, f = map(np.stack, zip(*members, strict=True))
        rows, bins = cal.summarize(model, e, s)
        tables["marginals"].extend(rows)
        tables["reliability"].extend(bins)
        arr = [a.reshape(6, *a.shape[2:]) for a in (e, s, rho, f)]
        tables["differences"].extend(joint.rows(model, panel, *arr))
        print(model, "both original 182-layout panels replayed exactly", flush=True)
        del e, s, rho, f, arr, members
    assert not pending and [len(x) for x in tables.values()] == [
        144,
        84,
        60,
        8,
        384,
        96,
        24,
    ]
    return tables


def main():
    r, _ = bind()
    names, group, raw = validate(r)
    files = [
        "diagnostic_plan.json",
        "attention_capacity_plan.json",
        "axis_labels.py",
        "reference/manifest.json",
        "real_results/scores.json",
        "real_diagnostics.py",
        "verify_real.py",
        "../20261229_attention_field/calibration.py",
        "../20261229_attention_field/joint_diagnostic.py",
        "../20261229_attention_field/joint_results/differences.csv",
        "../20261229_attention_field/calibration_results/marginals.csv",
    ]
    sources = {k: sha(HERE / k) for k in files}
    path = DEST / "manifest.json"
    if path.exists():
        manifest = r.read(path)
        assert manifest["sources"] == sources and manifest["exact_replays"] == 12
        assert all(sha(DEST / k) == v for k, v in manifest["tables"].items())
        return
    tables = generate(r, names, group)
    validate_output(tables, raw)
    DEST.mkdir(exist_ok=True)
    hashes = {}
    for name, table in tables.items():
        dest = DEST / (name + ".csv")
        payload = cal.csv_bytes(table)
        if not dest.exists():
            dest.write_bytes(payload)
        assert payload == dest.read_bytes()
        hashes[dest.name] = sha(dest)
    write_json(
        path,
        dict(
            sources=sources,
            tables=hashes,
            exact_replays=12,
            layouts=names,
            scope="Frozen 2019 development, mm. 180 origins and 223 query coordinates. No parameter updates.",
            actions="Full S is the comparator. Macro RMSE changes weight sites equally within each stratum and member. Alignment and MSE weight available records equally.",
            changes="S minus U, with odd/even/remaining terms of the squared error identity. No causal attribution to retraining.",
            differences="Raw uncentred Gaussian differences. Near0 restricts to eligible months. Repeated cases are not independent.",
        ),
    )


if __name__ == "__main__":
    main()
