"""Apply previously frozen models without refitting them to any new region."""

import argparse
import time

import numpy as np
import pandas as pd
import torch
from transfer_setup import BASE, HERE, REGIONS, YEARS, sha
from casework import Frame, Save, complete, frames, network, prepare, report
from switches import compact
from forecast import Model, metadata, model_version
from freeze import require_seal
from neural import NET
from spec import Case, SEEDS
from verification import save_table

CORE = (
    "season",
    "split",
    "gru",
    "persistence",
    "harmonic",
    "twelve",
    "anomaly",
    "damped",
    "ridge",
    "linear",
    "fast_only",
    "slow_only",
)
REPLACE = ("gru_zero", "gru_prev", "gru_history")
STACK = CORE + REPLACE


def code():
    identity = model_version()
    for name in ["switches", "observations", "transfer_setup", "casework", "originals"]:
        identity[name] = sha(HERE / (name + ".py"))
    for name in (
        "geometry.csv",
        "sonde_geometry.csv",
        "issuance_plan.json",
        "protocol.json",
    ):
        identity[name] = sha(HERE / name)
    identity["first"] = sha(BASE / "release_receipt.json")
    for kind in ["gru", "today_support_off"]:
        for i in SEEDS[:2] if kind == "gru" else SEEDS:
            label = f"{kind}_48_{i}_10000"
            identity[label] = sha(NET / (label + ".pt"))
    return identity


def paths(m, f, net):
    z, h, r, q, o, cut = net
    yield from m.results(f, z, h, r, q, CORE, 2017)
    yield from compact(m, f, z, h, r, q)


def issue(case, model):
    start = time.monotonic()
    version = code()
    if complete(case, "core", version):
        print("verified", case.path.name, flush=True)
        return
    net = network(case)
    z, h, r, q, o, cut = net
    f = prepare(net)
    archive = Save(case, "core", version)
    archive.write("info.npz", metadata(f, r, q))
    methods = []
    for name, p in paths(model, f, net):
        methods.append(name)
        assert p.shape == (len(o), len(q), 90)
        if name in ["season", "twelve", "harmonic"]:
            p = f["mu" if name == "harmonic" else name]
        if name == "persistence":
            assert np.max(np.ptp(p, axis=-1)) == 0.0
            p = p[..., 0]
        archive.write(name + ".npy", p)
    assert sorted(methods) == sorted(STACK)
    assert version == code()
    archive.commit(
        methods=methods,
        sites=len(q),
        references=len(r),
        eligible=len(f["refs"]),
        issues=len(o),
        first=int(o[0]),
        last=int(o[-1]),
        last_history=len(z) - 1,
    )
    dist = case.info()["nearest_km"]
    print(
        case.path.name,
        len(q),
        len(r),
        len(f["refs"]),
        round(float(np.nanmedian(dist)), 2),
        round(time.monotonic() - start, 2),
        flush=True,
    )


def audit(case, model):
    rows = []
    rng = np.random.default_rng(20261225 + case.year * 10 + len(case.query()))
    ids = np.sort(
        rng.choice(len(case.query()), min(len(case.query()), 9), replace=False)
    )
    for i in [
        0,
        58 + int(case.year % 4 == 0),
        int(rng.integers(70, 241)),
        len(case.orig) - 1,
    ]:
        net = network(case, i, ids)
        f = prepare(net)
        for k, p in paths(model, f, net):
            error = np.abs(case.read(k)[i, ids] - p[0])
            assert error.max() < 0.005, (case, i, k, error.max())
            rows.append(
                dict(
                    panel=case.key,
                    year=case.year,
                    issue=i,
                    model=k,
                    values=error.size,
                    max_mm=error.max(),
                    mean_mm=error.mean(),
                )
            )
    print(case.path.name, "max", max(v["max_mm"] for v in rows), flush=True)
    return rows


def replay(model):
    """Check actual western annual states at the earlier 222 positions."""
    from forecast import reference_data

    rows = []
    for yr in range(2022, 2026):
        original = Case("original", yr)
        z0, h0, r0, q0, o0 = reference_data(original)
        z, h, r, q, o, cut = network(Frame("west", "target", yr))
        np.testing.assert_equal(z0[: len(z)], z)
        np.testing.assert_equal(h0[: len(z)], h)
        np.testing.assert_array_equal(r.station, r0.station)
        ids = np.arange(3, len(q0), 13)
        net = (z, h, r, q0.iloc[ids].reset_index(drop=True), o, cut)
        f = prepare(net)
        for k, v in model.results(f, *net[:4], CORE, 2017):
            x = original.read(k)[: len(o), ids]
            err = np.abs(x - v)
            assert err.max() < 0.005, (yr, k, err.max())
            rows.append(
                dict(
                    year=yr,
                    model=k,
                    values=x.size,
                    max_mm=err.max(),
                    mean_mm=err.mean(),
                )
            )
    d = pd.DataFrame(rows)
    print(d.groupby("model").max_mm.max().to_string())
    save_table(d, "core_replay", HERE)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["issue", "audit", "replay", "report"])
    p.add_argument("--regions", nargs="+", choices=REGIONS, default=REGIONS)
    p.add_argument("--years", nargs="+", type=int, choices=YEARS, default=YEARS)
    a = p.parse_args()
    torch.set_num_threads(3)
    require_seal()
    model = Model()
    if a.action == "replay":
        replay(model)
    elif a.action == "report":
        report("core", code())
    else:
        out = []
        for case in frames(a.regions, years=a.years):
            if a.action == "issue":
                issue(case, model)
            else:
                out += audit(case, model)
        if tuple(a.regions) == REGIONS and tuple(a.years) == YEARS:
            if a.action == "audit":
                save_table(pd.DataFrame(out), "core_cutoff", HERE)
            else:
                report("core", code())
