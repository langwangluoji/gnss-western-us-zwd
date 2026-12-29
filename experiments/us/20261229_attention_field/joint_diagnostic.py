"""Frozen 2019 Gaussian differences, native dependence versus independent marginals."""

import csv
from pathlib import Path
from unittest.mock import patch

import numpy as np
import calibration as cal

HERE = Path(__file__).resolve().parent
OUT = HERE / "joint_results"
PREVIOUS = HERE.parent / "20261227_architecture_refinement/results_E/uncertainty.csv"
RAW = HERE / "real_results/contrast_pairs.csv"
MARGINAL = HERE / "calibration_results/marginals.csv"
CASES = {
    "near0": 35938,
    "same06": 29698,
    "cross06": 72134,
    "near0_all": 36067,
    "near6_all": 36067,
}


def correlation(a, b, memory=None):
    """Last axis of a,b holds shared factors. Only same-site 0-6 uses memory."""
    corr = (a * b).sum(-1)
    if memory is not None:
        if memory.shape != (*corr.shape, 7):
            raise ValueError("Expected the seven lead-specific memory parameters")
        rem = (1 - (a * a).sum(-1)) * (1 - (b * b).sum(-1))
        corr += np.sqrt(rem) * memory[..., 1:].prod(-1)
    if not np.isfinite(corr).all() or (abs(corr) >= 1).any():
        raise ValueError("Invalid pair correlation")
    return corr


def difference_sd(a, b, corr):
    return np.sqrt(a * a + b * b - 2 * a * b * corr)


def panel(r, errors):
    ts = r.j.obs.orig
    data = HERE.parents[2] / "artifacts/ground_field_v2/data_v1"
    with (data / "split.csv").open(encoding="utf-8-sig") as f:
        dev = [row for row in csv.DictReader(f) if row["role"] == "dev"]
    names = np.asarray([row["station"] for row in dev])
    with np.load(data / "geometry.npz") as geo:
        np.testing.assert_array_equal(geo["dev_ids"], names)
        xy = geo["dev"][:, :2].astype(float) * 1000
    ok = np.isfinite(errors).all(-1)
    n = ok.sum(0)
    chosen = {}
    for idx in np.lexsort((names, -n)):
        if n[idx] >= 120:
            chosen.setdefault(dev[idx]["physical_group"], idx)
    keep = np.asarray(sorted(chosen.values()))
    valid = ok[:, keep]
    assert valid.shape == (180, 177) and valid.sum() == 29698
    i, j = np.triu_indices(len(keep), 1)
    d = np.linalg.norm(xy[keep[i]] - xy[keep[j]], axis=-1)
    near = (d > 0) & (d <= 25)
    i, j = i[near], j[near]
    both = valid[:, i] & valid[:, j]
    assert both.sum() == 36067 and len(i) == 225
    monthly = both.copy()
    months = ts.astype("datetime64[h]").astype("datetime64[M]")
    for m in np.unique(months):
        sel = months == m
        monthly[sel] &= monthly[sel].sum(0) >= 6
    assert monthly.sum() == 35938 and monthly.any(0).all()
    a, b = keep[i], keep[j]
    return {
        "near0": (a, b, 0, 0, monthly),
        "same06": (keep, keep, 0, 6, valid),
        "cross06": (np.r_[a, b], np.r_[b, a], 0, 6, np.tile(both, 2)),
        "near0_all": (a, b, 0, 0, both),
        "near6_all": (a, b, 6, 6, both),
    }


def replay(r, model, seed):
    factors, memory = [], []

    def capture(net, args):
        assert not net.training
        mu, _, (sd, rho, f) = net(*args)
        memory.append(rho.cpu().numpy())
        factors.append(f[..., [0, 6], :].cpu().numpy())
        return mu * 45 + 80, sd

    with patch.object(cal, "predict", capture):
        e, s = cal.evaluate(r, model, seed)
    rho = np.concatenate(memory).reshape(e.shape).astype(float)
    f = np.concatenate(factors).reshape(*e.shape[:-1], 2, 16).astype(float)
    assert np.isfinite(rho).all() and np.abs(rho).max() < 1
    assert np.isfinite(f).all() and (f * f).sum(-1).max() < 0.901
    return e.astype(float), s, rho, f


def rows(model, panel_info, e, s, rho, f):
    for name, (i, j, h, k, mask) in panel_info.items():
        t, p = np.nonzero(mask)
        a, b = i[p], j[p]
        error = e[:, t, a, h] - e[:, t, b, k]
        sa, sb = s[:, t, a, h], s[:, t, b, k]
        corr = correlation(
            f[:, t, a, h // 6],
            f[:, t, b, k // 6],
            rho[:, t, a] if name == "same06" else None,
        )
        assert error.shape == (6, CASES[name])
        for law, c in (("native", corr), ("independent", np.zeros_like(corr))):
            sd = difference_sd(sa, sb, c)
            yield dict(
                model=model,
                contrast=name,
                law=law,
                cases=len(t),
                corr_mean=c.mean(),
                **cal.metrics(error, sd),
            )


def read_table(path):
    return list(csv.DictReader(path.read_text(encoding="utf8").splitlines()))


def check_history(table):
    by_key = {(row["model"], row["contrast"], row["law"]): row for row in table}
    assert len(by_key) == 60
    for model in cal.MODELS:
        for name in CASES:
            native, independent = (
                by_key[model, name, law] for law in ("native", "independent")
            )
            assert native["rmse_mm"] == independent["rmse_mm"]
        old = next(
            r
            for r in read_table(RAW)
            if r["model"] == model
            and r["seed"] == "0"
            and r["scale"] == "raw"
            and r["hi"] == "25"
            and r["layout"] == "pooled"
        )
        np.testing.assert_allclose(
            by_key[model, "near0", "native"]["rmse_mm"],
            float(old["rmse"]),
            atol=1e-9,
            rtol=0,
        )
    old = {r["name"]: r for r in read_table(PREVIOUS)}
    for name, suffix in (
        ("near0_all", "h0_h0"),
        ("near6_all", "h6_h6"),
        ("cross06", "h0_h6"),
    ):
        for law, col in (("native", "neural"), ("independent", "sites")):
            row = by_key["111", name, law]
            for v, metric in (
                ("coverage90", "cover90"),
                ("crps_mm", "crps"),
                ("nll_nats", "nll"),
            ):
                record = old[f"pair_0_25km_{suffix}.{metric}"]
                assert int(record["n"]) == row["cases"]
                np.testing.assert_allclose(
                    row[v], float(record[col]), rtol=0, atol=1e-9
                )


def main():
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    import real_replay as r

    audit = r.read(MARGINAL.with_name("audit.json"))
    assert cal.sources(r) == audit["sources"]
    assert audit["files"][MARGINAL.name] == r.sha(MARGINAL)
    raw = r.read(RAW.with_name("scores.json"))
    assert raw["tables"]["contrast_pairs"] == r.sha(RAW)
    sources = {
        p.relative_to(HERE.parent).as_posix(): r.sha(p)
        for p in (
            Path(__file__).resolve(),
            HERE / "calibration.py",
            MARGINAL,
            RAW,
            PREVIOUS,
            HERE.parent / "20261216_v39_history/dynamics.py",
            HERE.parent / "20261225_field_learning/innovations.py",
            MARGINAL.with_name("audit.json"),
            RAW.with_name("scores.json"),
        )
    }
    table = []
    info = None
    for model in cal.MODELS:
        e, s, rho, f = (
            np.concatenate(v)
            for v in zip(*(replay(r, model, seed) for seed in cal.SEEDS))
        )
        if info is None:
            info = panel(r, e[0])
            support = np.isfinite(e[0])
        assert (np.isfinite(e) == support).all()
        old = next(
            v
            for v in read_table(MARGINAL)
            if v["model"] == model and v["period"] == "now" and v["seed"] == "both"
        )
        valid = np.isfinite(e[..., 0])
        for key, value in cal.metrics(e[..., 0][valid], s[..., 0][valid]).items():
            np.testing.assert_allclose(value, float(old[key]), atol=1e-10, rtol=0)
        result = list(rows(model, info, e, s, rho, f))
        table.extend(result)
        print(
            model,
            [(v["contrast"], v["law"], round(v["crps_mm"], 5)) for v in result],
            flush=True,
        )
        del e, s, rho, f
    check_history(table)
    OUT.mkdir(exist_ok=True)
    result = OUT / "differences.csv"
    payload = cal.csv_bytes(table)
    if not result.exists():
        result.write_bytes(payload)
    assert result.read_bytes() == payload
    meta = dict(
        sources=sources,
        files={result.name: r.sha(result)},
        exact_replays=12,
        scope="Post hoc 2019 development. Three 182-code layouts and two frozen seeds. "
        "Pool losses over observed cases, layouts and seeds. Records repeat each case six times.",
        panel="177 physical representatives with at least 120 complete 0 to 6 h trajectories. "
        "225 unordered pairs in (0,25] km. All differences are raw, without centering.",
        contrasts="near0 uses >=6 shared issues per pair-month. near0_all and near6_all use all shared "
        "issues. same06 is lead 0 minus 6 at one site. cross06 uses both orders of every "
        "nearby pair at leads 0 and 6, with all shared issues.",
        method="Unchanged Gaussian marginals. Native correlation is the inner product of shared factors. "
        "At one site add the two local loadings sqrt(1-||f||^2) multiplied together and by "
        "rho[1] through rho[6]. rho[0] is unused. Independent fixes correlation to zero. "
        "Difference variance equals sa^2+sb^2-2*sa*sb*correlation. Coverage is a fraction.",
        checks="Exact mean-error arrays and pooled current marginal scores for all six models. "
        "Raw near0 RMSE against contrast_pairs.csv. Graph 111 all-pair CRPS, coverage90 "
        "and NLL against the prior frozen uncertainty study at h0, h6 and across leads.",
    )
    record = OUT / "audit.json"
    if record.exists():
        assert r.read(record) == meta
    else:
        r.write(record, meta)


if __name__ == "__main__":
    main()
