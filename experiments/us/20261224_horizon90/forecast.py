"""Produce complete daily trajectories. No access to assessment observations."""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from analogue import controls as analogues
from background import apply
from compare import prediction, windows
from daily import HERE, dump, sha, timeidx
from filters import CLOCK, direct, fit, pooled
from innovation import aligned_cycle, family, histories
from innovation import sufficient as aligned_stats
from neural import H, forward, load_net
from scipy.spatial.distance import cdist
from season import xy
from separation import (
    W,
    climatology,
    compose,
    contenders,
    fast_linear,
    slow_response,
    sufficient,
)
from spec import MAIN, PRED, RANDOM, REGIONS, SEEDS, cases
from state import FIT, calendar, source, state


FAST = "today_support_off"
MATCHED = {
    "daily": "today_ns_daily",
    "radial": "today_ns_radial",
    "noland": "today_ns_noland",
    "noclock": "today_ns_noclock",
    "static": "today_ns_fixed",
    "local": "today_ns_local",
    "support": "today",
}
DIRECT = ("mlp", "direct", "gru", "conditional90")
ALTERNATE = {"aligned", "aligned_fast", "innovation"}


class Model:
    """All supervised maps use only the CAS fitting pool in 2006–16."""

    def __init__(self):
        self.stats = pooled()
        self.ridge = direct(self.stats, end=1)
        self.long = direct(self.stats)
        self.day = direct(self.stats, hours=False)
        self.scalar = fit(self.stats, [self.stats["day"][:1]], [0.0])
        self.offset = contenders(sufficient(FIT))
        self.other = family(aligned_stats(FIT))["month_ridge"]
        self.nets = {}

    def member(self, f, kind, seed):
        name = f"{kind}_48_{seed}_10000"
        if name not in self.nets:
            self.nets[name] = load_net(name, self.stats)
        return forward(f, self.nets[name])

    def ensemble(self, f, kind=FAST):
        seeds = SEEDS[:2] if kind in DIRECT else SEEDS
        return np.mean([self.member(f, kind, k) for k in seeds], axis=0, dtype="f4")

    def response(self, f):
        v = fast_linear(f, self.ridge)
        v[..., :H] = self.ensemble(f)
        return v

    def core(self, f):
        return compose(f, self.response(f), slow_response(f, self.offset["month"]))

    def results(self, f, z, hours, r, q, methods, stop_year):
        assert "labels" not in f
        methods = set(methods)
        assert not methods - set(MAIN)
        c = windows(f["season"])
        m = windows(f["mu"])
        s = windows(f["scale"])
        slow = slow_response(f, self.offset["month"])
        linear = fast_linear(f, self.ridge)
        fast = linear.copy()
        terms = [self.member(f, FAST, k) for k in SEEDS]
        fast[..., :H] = np.mean(terms, axis=0, dtype="f4")

        def absolute(x):
            return np.maximum(0, m + s * x)

        def mix(x, delta=slow, gate=W):
            return compose(f, x, delta, gate)

        for name in MAIN:
            if name not in methods:
                continue
            if name == "season":
                yield name, c
            elif name == "split":
                yield name, mix(fast)
            elif name == "persistence":
                yield name, prediction(f, method="persist")
            elif name == "harmonic":
                yield name, m
            elif name == "twelve":
                yield name, windows(f["twelve"])
            elif name == "anomaly":
                yield name, prediction(f, method="anomaly")
            elif name == "damped":
                decay = np.exp(-np.maximum(0, CLOCK - 2) / 5).astype("f4")
                yield name, absolute(fast_linear(f, self.scalar) * decay)
            elif name == "ridge":
                yield name, absolute(fast_linear(f, self.long))
            elif name == "ridge_daily":
                yield name, absolute(fast_linear(f, self.day))
            elif name == "linear":
                yield name, mix(linear)
            elif name == "fast_only":
                yield name, mix(fast, 0.0)
            elif name == "slow_only":
                yield name, np.maximum(0, c + (1 - W) * s * slow)
            elif name == "regional":
                yield name, mix(fast, slow_response(f, self.offset["regional_smooth"]))
            elif name == "prior_year":
                dummy = state(
                    z, hours, r, q, f["orig"], int(f["cut"]), displacement=365
                )
                dummy["season"] = f["season"]
                yield name, self.core(dummy)
            elif name in ALTERNATE:
                if name == next(i for i in MAIN if i in ALTERNATE and i in methods):
                    aligned, b = aligned_cycle(f, z, r, q)
                    second = {**f, "season": aligned}
                if name == "aligned":
                    yield name, windows(aligned)
                elif name == "aligned_fast":
                    yield name, compose(second, fast, 0.0)
                else:
                    x = histories(f, z, r, q, b)
                    yield name, compose(second, fast, x @ self.other.astype("f4"))
            elif name == "fixed":
                cut = timeidx(f"{stop_year}-01-01")
                assert cut <= f["cut"]
                if cut == f["cut"]:
                    yield name, c
                else:
                    t = np.arange(f["orig"][0], f["orig"][-1] + 91)
                    _, _, _, u, v = apply(z[:cut], r, q, t, cut, 4, "orography")
                    fixed = {
                        **f,
                        "cut": cut,
                        "mu": u.astype("f4"),
                        "scale": v.astype("f4"),
                    }
                    yield name, windows(climatology(fixed, z[:cut], r, q)["season"])
            elif name in ("date_matched", "analogue", "tau8"):
                if name == next(
                    i
                    for i in MAIN
                    if i in ("date_matched", "analogue", "tau8") and i in methods
                ):
                    for label, a in analogues(f, z, r, q):
                        field = {
                            "date_matched": "date_matched",
                            "analogue_combined": "analogue",
                            "tau8": "tau8",
                        }.get(label)
                        if field in methods:
                            yield field, a
                        if label == "analogue_combined":
                            break
            elif name in MATCHED or name.startswith("s") and name[1:].isdigit():
                x = fast.copy()
                if name in MATCHED:
                    x[..., :H] = self.ensemble(f, MATCHED[name])
                    if name == "daily":
                        x[..., H:] = fast_linear(
                            f, direct(self.stats, end=1, hours=False)
                        )[..., H:]
                    if name == "radial":
                        x[..., H:] = fast_linear(
                            f, direct(self.stats, end=1, directions=False)
                        )[..., H:]
                    if name == "local":
                        hr = self.stats["hour"].reshape(4, -1)[:, 0]
                        b0 = fit(
                            self.stats, [self.stats["day"][:1], hr], [0.015, 0.005]
                        )
                        x[..., H:] = fast_linear(f, b0)[..., H:]
                else:
                    x[..., :H] = terms[SEEDS.index(int(name[1:]))]
                yield name, mix(x)
            elif name in DIRECT:
                yield name, absolute(self.ensemble(f, name))
            elif name in ("taper2", "taper8"):
                yield (
                    name,
                    mix(
                        fast,
                        slow,
                        np.exp(-np.maximum(CLOCK - 3, 0) / float(name[-1])).astype(
                            "f4"
                        ),
                    ),
                )
            elif name == "short_only":
                yield name, mix(fast, 0.0, (CLOCK <= 7).astype("f4"))
            elif name == "harmonic_fast":
                yield name, absolute(W * fast)
            elif name in ("distance_only", "height_lapse"):
                yield name, windows(f[name])
            else:
                raise ValueError(name)


def reference_data(case):
    q = case.query()
    r, z, h = source(case.product, case.key, case.year)
    dist = cdist(xy(q), xy(r))
    keep = dist.min(0) >= (2.0 if case.soundings else 0.0)
    r = r[keep].reset_index(drop=True)
    orig = calendar(case.year, case.full)
    end = orig[-1] + 1
    return z[:end, keep], h[:end, keep], r, q, orig


def setup(z, h, r, q, orig, extras=False):
    cut = orig[0]
    f = state(z, h, r, q, orig, cut, extras=extras)
    f.update(climatology(f, z[:cut], r, q))
    return f


def metadata(f, r, q):
    dist = cdist(xy(q), xy(r))
    eligible = r.station.isin(f["refs"]).to_numpy()
    near = 30 * np.expm1(f["aux"][:, :, 5])
    geom = q[
        ["lat", "lon", "height", "coast_km", "rough", "slope_e", "slope_n", "dheight"]
    ]
    return dict(
        names=f["stations"],
        origins=f["orig"],
        refs=f["refs"],
        planned=r.station.to_numpy(dtype=str),
        refcount=f["ref_count"],
        scale=f["scale"],
        support=f["aux"],
        density=f["density"],
        nearest_km=near,
        nominal_km=dist.min(1),
        eligible_km=dist[:, eligible].min(1),
        geo=geom.to_numpy(),
        fields=geom.columns.to_numpy(dtype=str),
        cut=f["cut"],
    )


def reduced_sets(case, f, r, q):
    near = cdist(xy(r), xy(q)).min(1) < 25.0
    eligible = r.station.isin(f["refs"]).values
    yield "hole", ~near
    # Match both the total count and the number with eligible climate histories.
    if case.name == "original":
        for seed in range(RANDOM):
            rng = np.random.default_rng(20261224 + seed)
            rm = np.zeros_like(near)
            for pool in (eligible, ~eligible):
                choices = np.flatnonzero(pool)
                rm[
                    rng.choice(choices, size=int((near & pool).sum()), replace=False)
                ] = True
            assert (
                rm.sum() == near.sum()
                and (rm & eligible).sum() == (near & eligible).sum()
            )
            yield f"random{seed}", ~rm


def one(model, case):
    t = time.monotonic()
    dest = case.path
    dest.mkdir(exist_ok=True, parents=True)
    info = dest / "manifest.json"
    if info.exists():
        old = json.loads(info.read_bytes())
        if old["source"] != model_version():
            raise RuntimeError(
                "Existing forecast made with different source. Preserve it and version the run."
            )
        for entry in old["files"]:
            assert sha(dest / entry["name"]) == entry["sha256"]
        print("verified", dest.name, flush=True)
        return
    z, h, r, q, o = reference_data(case)
    f = setup(z, h, r, q, o, extras=case.name == "original")
    shape = (len(o), len(q), 90)
    np.savez(dest / "meta.npz", **metadata(f, r, q))
    recorded = []

    def save(name, p):
        assert p.shape == shape and np.isfinite(p).all() and p.min() >= 0
        assert name not in recorded
        out = dest / (name + ".npy")
        tmp = out.with_suffix(".tmp.npy")
        np.save(tmp, np.ascontiguousarray(p, dtype="f4"))
        os.replace(tmp, out)
        recorded.append(name)

    for name, p in model.results(
        f, z, h, r, q, case.methods, 2022 if case.product == "ngl" else 2017
    ):
        save(name, p)
    assert set(case.methods) == set(recorded)
    shifts = {}
    if case.name in ("original", "additional", "balloon", "replay", "balloon_cas"):
        for name, keep in reduced_sets(case, f, r, q):
            g = setup(z[:, keep], h[:, keep], r[keep].reset_index(drop=True), q, o)
            save(name, model.core(g))
            if name == "hole":
                save("hole_season", windows(g["season"]))
            shifts[name] = {
                "removed": sorted(r.loc[~keep, "station"].tolist()),
                "retained": len(g["refs"]),
            }
    files = [
        dict(name=p.name, sha256=sha(p))
        for p in sorted([dest / "meta.npz", *(dest / (n + ".npy") for n in recorded)])
    ]
    manifest = dict(
        case=case.name,
        year=case.year,
        layout=case.key,
        product=case.product,
        shape=shape,
        variants=recorded,
        first=int(o[0]),
        last=int(o[-1]),
        cut=int(f["cut"]),
        refs=len(f["refs"]),
        min_active=int(f["ref_count"].min()),
        median_active=float(np.median(f["ref_count"])),
        mask=shifts,
        source=model_version(),
        files=files,
    )
    dump(manifest, info)
    print(
        dest.name,
        len(recorded),
        shape,
        len(f["refs"]),
        round(time.monotonic() - t, 1),
        flush=True,
    )


def model_version():
    keys = [
        "forecast",
        "spec",
        "neural",
        "filters",
        "daily",
        "separation",
        "innovation",
        "align",
        "cycle_control",
        "state",
        "bank",
        "background",
        "season",
        "compare",
        "analogue",
        "products",
    ]
    return {k: sha(HERE / (k + ".py")) for k in keys}


def training_report(model):
    rows = []
    for tag, b, fields in [
        ("month", model.offset["month"], [4, 5]),
        ("alternate", model.other, [3, 4]),
        ("regional_smooth", model.offset["regional_smooth"], [1]),
    ]:
        for j in fields:
            for lead, x in enumerate(b[j]):
                rows.append(dict(method=tag, feature=j, lead=lead + 1, beta=x))
    pd.DataFrame(rows).to_csv(
        HERE / "response_coefficients.csv", index=False, float_format="%.10f"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--regions", choices=REGIONS, nargs="+", default=REGIONS)
    args = parser.parse_args()
    torch.set_num_threads(3)
    PRED.mkdir(exist_ok=True, parents=True)
    m = Model()
    training_report(m)
    for case in cases(args.regions):
        one(m, case)
