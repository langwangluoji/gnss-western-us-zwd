"""Apply sparse-network adjustments at prediction time without any richer view."""

from time import monotonic
import numpy as np
from domain import STORE, HERE, read, digest, dump, inputs
from distill_fit import FIT, DEV, METHODS, NEW, dr, cal, sources

ADAPTED = tuple(x for x in METHODS if x != "original")
ISSUE = HERE / "distillation_issued.json"


def apply(m, s, gap, models):
    if not (np.isfinite(m + s).all() and s.min() > 0 and np.isfinite(gap).all()):
        raise ArithmeticError("Nonfinite sparse input")
    out = {n: np.empty((*m.shape, 2)) for n in ADAPTED}
    for h in range(7):
        mu = m[..., h]
        sd = s[..., h]
        B = cal.design(gap, mu, sd)
        for name in ADAPTED:
            loc, scale = cal.transform(mu, sd, B, models[h][name])
            out[name][..., h, 0] = loc
            out[name][..., h, 1] = scale
            if name in ("soft_global", "soft_scale"):
                np.testing.assert_array_equal(loc, mu)
    return out


def load(key, seed):
    root = dr.thin.HOME / key / "cpu"
    return root / f"continued_{seed}.npz", dr.HOME / "issued" / f"{key}_{seed}.npz"


def predict_only(path):
    with np.load(path) as a:
        mu = a["p"].astype(float)
        sd = a["s"].astype(float) * np.array(read(cal.RAW)["scale"])
    return mu, sd


def checkfit():
    rec = read(FIT)
    assert sources() == rec["sources"] and rec["diagnostics"] == digest(DEV)
    dense = read(cal.OUT)["models"]
    for n in dr.thin.SIZES:
        models = rec["models"][str(n)]
        assert len(models) == 7
        for k, model in enumerate(models):
            assert set(model) == set(METHODS)
            assert model["dense_fit"] == dense[k]["affine_x"]
            for name in NEW:
                a = model[name]
                assert a["gap_nats"] <= 1e-5 and a["gradient"] <= 1e-5
                assert a["risk"] <= a["initial"] + 1e-8
    return rec["models"]


def issuance():
    dr.thin.open_plan()
    dr.verify()
    dr.thin.check()
    models = checkfit()
    data = inputs()
    ix, layouts, _ = dr.thin.sample(data)
    restricted = np.arange(2, len(data["q"]), 11)
    start = monotonic()
    meta = {}
    for key, mask in layouts.items():
        n = str(int(mask.sum()))
        view = dr.thin.filtered(data, ix, mask)
        gap = dr.mf.field(view)
        few = dr.mf.field(dict(view, q=view["q"][restricted]))
        np.testing.assert_allclose(gap[:, restricted], few, rtol=0, atol=1e-11)
        for seed in dr.SEEDS:
            raw, dest = load(key, seed)
            original = digest(raw)
            assert original == read(raw.with_suffix(".json"))["values"]
            mu, sd = predict_only(raw)
            result = apply(mu, sd, gap, models[n])
            part = apply(mu[:, restricted], sd[:, restricted], few, models[n])
            err = max(np.abs(result[k][:, restricted] - part[k]).max() for k in ADAPTED)
            assert err < 1e-10
            h = dr.thin.arrays(dest, **result)
            meta[dest.name] = dict(
                base=original, key=key, seed=seed, packet=h, error=err
            )
            print(key, seed, h[:8], err, round(monotonic() - start, 1), flush=True)
            del part, result
    dump(
        ISSUE,
        dict(
            fit=digest(FIT),
            code=digest(HERE / "distill_issue.py"),
            reference=digest(STORE / "references.npz"),
            subsets=digest(dr.thin.REG),
            forecasts=meta,
        ),
    )
    print(evidence())


def evidence(inventory=False):
    if inventory and not ISSUE.is_file():
        return dict(pending=ISSUE.name)
    r = read(ISSUE)
    checkfit()
    assert r["code"] == digest(HERE / "distill_issue.py") and r["fit"] == digest(FIT)
    assert r["reference"] == digest(STORE / "references.npz") and r[
        "subsets"
    ] == digest(dr.thin.REG)
    ix, layouts, _ = dr.thin.sample(inputs())
    assert len(r["forecasts"]) == 2 * len(layouts)
    for layout in layouts:
        for seed in dr.SEEDS:
            raw, dest = load(layout, seed)
            rec = r["forecasts"][dest.name]
            assert (
                rec["key"] == layout and rec["seed"] == seed and rec["error"] < 1.0e-10
            )
            assert digest(raw) == rec["base"] and digest(dest) == rec["packet"]
            mu, sd = predict_only(raw)
            with np.load(dest) as packet:
                assert set(packet.files) == set(ADAPTED)
                for k in ADAPTED:
                    a = packet[k]
                    m, s = a[..., 0], a[..., 1]
                    assert a.shape == (len(ix), 150, 7, 2) and np.isfinite(a).all()
                    assert (
                        s.min() > 0
                        and (sd / s).min() >= 0.4 - 1.0e-11
                        and (sd / s).max() <= 2.5 + 1.0e-11
                    )
                    assert (np.abs(m - mu) / s).max() <= 1.0 + 1.0e-11
                    if k in ("soft_global", "soft_scale"):
                        np.testing.assert_array_equal(m, mu)
    return dict(
        training=digest(dr.SOURCE), parameters=digest(FIT), output=digest(ISSUE)
    )


if __name__ == "__main__":
    issuance()
