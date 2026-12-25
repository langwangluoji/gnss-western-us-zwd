"""Marginal calibration and full-panel log scores on a single common record mask."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr

from domain import read, table, digest, STORE
from margin_cal import PRED, HOME, SEEDS, RAW, VARIANTS, evidence
from resampling import Blocks, Macro, DRAWS, stats, time_sum, ENDPOINTS, ratio
from law_intervals import crps
from coherence_score import laws
from innovations import trajectory
from field_law import score_parts, dense

NAMES = ("original", *VARIANTS)
FAMILY = (
    "affine_x-original",
    "affine_x-affine",
    "affine_x-scale_x",
    "scale_x-original",
)
NINETY = 1.6448536269514722


def metrics(y, p, s):
    assert p.shape == s.shape == y.shape and (s > 0).all()
    e = p - y
    z = e / s
    return dict(
        nll=0.5 * np.log(2 * np.pi) + np.log(s) + 0.5 * z**2,
        crps=crps(e, s),
        width90=2 * NINETY * s,
        coverage90=(abs(z) <= NINETY).astype(float),
        bias=e,
        mae=abs(e),
        negative=ndtr(-p / s),
        squared=e * e,
    )


def pooled(blocks, x):
    """Time x space bootstrap totals with per-cell validity already applied."""
    assert x.ndim == 2
    values = time_sum(x, blocks.t)
    return np.einsum("ds,ds->d", blocks.B @ values, blocks.station)


def differences(record, sim=False):
    bank = {**record}
    for pair in (
        *FAMILY,
        "affine-original",
        "scale-original",
        "scale_x-scale",
        "affine-scale",
    ):
        a, b = pair.split("-")
        bank[pair] = record[a] - record[b]
    return stats(bank, simultaneous=FAMILY if sim else None)


def member(seed):
    with np.load(PRED / f"continued_{seed}.npz") as raw:
        mu = raw["p"].astype(float)
        s = raw["s"].astype(float) * np.array(read(RAW)["scale"])
        f = raw["f"].astype(float)
        r = raw["r"].astype(float)
    bank = {"original": (mu, s)}
    with np.load(HOME / f"adapted_{seed}.npz") as d:
        bank.update({m: (d["mu_" + m], d["sd_" + m]) for m in VARIANTS})
    return bank, f, r


def scalar_scores(y, bank, macro):
    totals = {}
    blocks = macro.blocks
    observed = np.isfinite(y)
    assert np.array_equal(macro.observed, observed)
    valid = observed & macro.eligible[None]
    denom = [pooled(blocks, m.astype(float)) for m in np.moveaxis(valid, 2, 0)]
    for name, (p, s) in bank.items():
        score = macro.evaluate(p - y)[:, 0, 0]
        for h, lead in enumerate(ENDPOINTS):
            totals.setdefault(("macro", lead), {})[name] = score[:, h]
        for h in range(7):
            j = valid[..., h]
            for k, val in metrics(y[..., h], p[..., h], s[..., h]).items():
                res = ratio(pooled(blocks, np.where(j, val, 0.0)), denom[h])
                np.testing.assert_allclose(
                    res[0], val[j].mean(), rtol=1e-10, atol=1e-10
                )
                if k == "squared":
                    k = "micro_rmse"
                    res = np.sqrt(res)
                totals.setdefault((k, ENDPOINTS[h]), {})[name] = res
    return totals


def verify_joint(y, mu, s, rep, score):
    c = dense(*rep)
    scale = s.ravel()
    cov = c * scale[:, None] * scale[None]
    sign, det = np.linalg.slogdet(cov)
    assert sign == 1
    e = (y - mu).ravel()
    check = 0.5 * np.log(2 * np.pi) + 0.5 * (det + e @ np.linalg.solve(cov, e)) / y.size
    np.testing.assert_allclose(score, check, rtol=1e-8, atol=1e-8)


def panel(y, bank, r, f, S, verify=False):
    n = len(y)
    assert y.shape == (n, 7) and n >= 8 and np.isfinite(y).all()
    local = np.linalg.cholesky(trajectory(f, r, local=True))
    temporal = np.linalg.cholesky(trajectory(f, r))
    result = {}
    for name, (p, s) in bank.items():
        for mode, rep in (
            ("neural", (local, None, f)),
            ("field_ml", (temporal, S, None)),
        ):
            q = score_parts(y, p, s, *rep)
            if verify:
                verify_joint(y, p, s, rep, q[0])
            result[(mode, name)] = q
    return result


def joint_scores(y, bank, r, f, S, macro):
    visible = np.isfinite(y).all(-1) & macro.eligible.all(-1)[None]
    good = visible.sum(1) >= 8
    raw = np.zeros((len(y), 2, len(NAMES), 3))
    assert good.sum() > 0
    ix = np.flatnonzero(good)
    for i in ix:
        ok = visible[i]
        c = S(i)[:, ok][:, :, ok]
        arrays = {k: (p[i, ok], s[i, ok]) for k, (p, s) in bank.items()}
        values = panel(y[i, ok], arrays, r[i, ok], f[i, ok], c)
        if i in (ix[0], ix[-1]):
            m = np.arange(min(12, ok.sum()))
            panel(
                y[i, ok][m],
                {k: (a[m], b[m]) for k, (a, b) in arrays.items()},
                r[i, ok][m],
                f[i, ok][m],
                c[:, m][:, :, m],
                True,
            )
        for j, v in enumerate(("neural", "field_ml")):
            for k, name in enumerate(NAMES):
                raw[i, j, k] = values[v, name]
    b = macro.blocks
    a = b.series(raw.reshape(len(y), -1), good[:, None].astype(float)).reshape(
        b.draws + 1, *raw.shape[1:]
    )
    np.testing.assert_allclose(a[0], raw[good].mean(0))
    ans = {}
    for j, law in enumerate(("neural", "field_ml")):
        for k, metric in enumerate(("nll", "log_volume", "quadratic")):
            ans[law, metric] = {name: a[:, j, l, k] for l, name in enumerate(NAMES)}
    return ans, int(good.sum())


def average(rows):
    return {
        k: {m: np.mean([a[k][m] for a in rows], axis=0) for m in NAMES} for k in rows[0]
    }


def run(sample, y, folder, seal, draws=DRAWS):
    assert evidence() == seal["fixed"]["margins"]
    cluster = Blocks(sample["ts"], sample["q"], draws=draws)
    macro = Macro(cluster, np.isfinite(y), 120)
    ok = np.isfinite(sample["z"][sample["ts"] - sample["start"]])
    b, S = laws(sample["g"], sample["q"], ok)
    marginal = []
    joint = []
    per_seed = []
    for seed in SEEDS:
        bank, f, r = member(seed)
        u = scalar_scores(y, bank, macro)
        v, n = joint_scores(y, bank, r, f, S, macro)
        for family, record in (("marginal", u), ("network", v)):
            for (name, endpoint), values in record.items():
                per_seed.extend(
                    dict(
                        family=family,
                        seed=seed,
                        first=name,
                        second=endpoint,
                        model=k,
                        estimate=x[0],
                    )
                    for k, x in values.items()
                )
        marginal.append(u)
        joint.append(v)
        del bank, f, r
        print("reference adaptation", seed, n, flush=True)
    a = average(marginal)
    d = pd.concat(
        [
            differences(panel, k == "nll" and l == "now").assign(lead=l, metric=k)
            for (k, l), panel in a.items()
        ],
        ignore_index=True,
    )
    out = average(joint)
    df = pd.concat(
        [
            differences(panel).assign(law=k, metric=l, issues=n)
            for (k, l), panel in out.items()
        ],
        ignore_index=True,
    )
    parents = pd.read_csv(folder / "field.csv")
    for method in ("neural", "field_ml"):
        row = parents[(parents.model == method) & (parents.group == "network")]
        assert n == row.issues_per_fit.item()
        np.testing.assert_allclose(
            out[method, "nll"]["original"][0], row.nll.item(), atol=1e-8, rtol=0
        )
    assert (
        np.max(
            np.abs(
                d[
                    (d.metric == "macro")
                    & d.name.isin(["scale-original", "scale_x-original"])
                ].estimate
            )
        )
        == 0
    )
    table(folder / "margin_scores.csv", d)
    table(folder / "margin_network.csv", df)
    table(folder / "margin_members.csv", pd.DataFrame(per_seed))
