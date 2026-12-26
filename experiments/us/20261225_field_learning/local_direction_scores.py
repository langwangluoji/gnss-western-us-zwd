"""Joint comparison for spatially varying directions, all single-site laws fixed."""

from time import monotonic
import numpy as np
import pandas as pd

from catalog import SEEDS, PRED
from domain import HERE, read, table
from point_analysis import eligible_mask
from resampling import Blocks, DRAWS, stats
from coherence_score import laws
from lag_fit import COLUMNS, weights
from spectral_fit import parameters
from spectral_scores import score, observation, METRICS
import spectral as spec
import local_direction as loc
from local_direction_fit import DEST, evidence


def compare(q, S, z, jac, u, v, p, W, static, aggregates=None, error=None):
    """z is [lead, site, member]. v is [site, C or D, axis, member]."""
    n = len(q)
    assert z.shape == (7, n, 2) and jac.shape == (7, 2) and S.shape == (7, n, n)
    assert v.shape == (n, 2, 2, 2)
    orig = spec.basis(q, W)
    result = {}
    for name in ("state", "full"):
        c = spec.covariance(S, orig, spec.lift(static[name], name, u))
        result[name] = score(c, z, jac, aggregates, error)
    del orig, c
    g = loc.components(q, W)
    detail = {name: [] for name in loc.MODELS[2:]}
    for member in range(2):
        view = slice(member, member + 1)
        args = (z[..., view], jac[:, view])
        if aggregates is not None:
            args = (*args, aggregates[..., view], error[..., view])
        current = loc.local_blocks(S, g, u, loc.feature(v[:, 0, :, member]))
        for tag, coef, sign in (
            ("transfer", static["state"], 1),
            ("local", p, 1),
            ("neutral", p, 0),
            ("reverse", p, -1),
        ):
            detail[tag].append(score(current.matrix(coef, sign), *args)[0])
        del current
        older = loc.local_blocks(S, g, u, loc.feature(v[:, 1, :, member]))
        detail["yesterday"].append(score(older.matrix(p), *args)[0])
        del older
    result.update(detail)
    frame = np.stack([result[key] for key in loc.MODELS])
    np.testing.assert_allclose(
        frame[:, :, 3],
        np.broadcast_to(frame[:1, :, 3], frame[:, :, 3].shape),
        atol=1e-10,
        rtol=1e-11,
    )
    np.testing.assert_allclose(frame[:, :, 0], frame[:, :, 3:10].mean(-1), atol=1e-11)
    if not np.isfinite(frame).all():
        raise ArithmeticError("Nonfinite forecast score")
    return frame


def development(p, stream, partial=False):
    tic = monotonic()
    W = weights()
    static = parameters()
    rows = []
    for q, S, z, jac, u, v in stream:
        rows.append(compare(q, S, z, jac, u, v, p, W, static))
        if len(rows) % 30 == 0:
            print("development", len(rows), round(monotonic() - tic, 1), flush=True)
    a = np.mean(rows, axis=(0, 2))
    out = pd.DataFrame(a, columns=COLUMNS, index=loc.MODELS)
    if not partial:
        assert len(rows) == 540
        earlier = pd.read_csv(HERE / "development_spectral.csv").set_index("name")
        np.testing.assert_allclose(
            out.loc[["state", "full"]],
            earlier.loc[["state", "full"]],
            atol=3e-9,
            rtol=1e-9,
        )
        print(out.round(6).to_string(), flush=True)
    return out.rename_axis("name").reset_index()


def records(sample, y, forecast, u, v, p):
    ts, q = sample["ts"], sample["q"]
    assert v.shape == (len(ts), len(q), 2, 2, 2)
    mask = np.isfinite(sample["z"][ts - int(sample["start"])])
    _, S = laws(sample["g"], q, mask)
    match = eligible_mask(y).all(-1)[None] & np.isfinite(y).all(-1)
    keep = match.sum(1) >= 8
    raw = np.zeros((len(y), len(loc.MODELS), len(SEEDS), len(METRICS)))
    W = weights()
    static = parameters()
    tic = monotonic()
    for i in np.flatnonzero(keep):
        ok = match[i]
        values = [
            observation(y[i, ok].astype(float), [x[i, ok] for x in f]) for f in forecast
        ]
        z, jac, aggregates, err = [np.stack(k, axis=-1) for k in zip(*values)]
        raw[i] = compare(
            q[ok].astype(float),
            S(i)[:, ok][:, :, ok],
            z,
            jac,
            u[i],
            v[i, ok],
            p,
            W,
            static,
            aggregates,
            err,
        )
        if (i + 1) % 200 == 0:
            print("local direction", i + 1, round(monotonic() - tic, 1), flush=True)
    assert keep.any() and np.isfinite(raw).all()
    return raw, keep


def intervals(blocks, raw, keep):
    a = raw.mean(axis=2)
    assert np.all(a[~keep] == 0)
    vals = blocks.series(a.reshape(len(a), -1), keep[:, None].astype(float))
    vals = vals.reshape(len(vals), len(loc.MODELS), len(METRICS))
    np.testing.assert_allclose(vals[0], a[keep].mean(0), atol=1e-10)
    data = []
    for j, metric in enumerate(METRICS):
        tab = dict(zip(loc.MODELS, vals[:, :, j].T))
        for key in loc.FAMILY:
            left, right = key.split("-")
            tab[key] = tab[left] - tab[right]
        row = stats(tab, simultaneous=loc.FAMILY if metric == "nll" else None)
        data.append(row.assign(metric=metric, issues=int(keep.sum())))
    members = []
    for m, name in enumerate(loc.MODELS):
        for i, seed in enumerate(SEEDS):
            avg = raw[keep, m, i].mean(0)
            members.append(dict(seed=seed, name=name, **dict(zip(METRICS, avg))))
    return pd.concat(data, ignore_index=True), pd.DataFrame(members)


def reconcile(folder, d, byseed):
    ref = pd.read_csv(folder / "spectral_scores.csv")
    other = pd.read_csv(folder / "spectral_members.csv")
    assert (
        ref.issues.nunique() == d.issues.nunique() == 1
        and d.issues.iloc[0] == ref.issues.iloc[0]
    )
    cols = ["estimate", "se", "lo", "hi"]
    for tag in ("state", "full"):
        a = ref[ref.name == tag].set_index("metric")
        b = d[d.name == tag].set_index("metric")
        np.testing.assert_allclose(
            a.loc[METRICS, cols], b.loc[METRICS, cols], atol=2e-8, rtol=3e-9
        )
        x = other[other.name == tag].set_index("seed")
        z = byseed[byseed.name == tag].set_index("seed")
        np.testing.assert_allclose(
            x.loc[list(SEEDS), METRICS],
            z.loc[list(SEEDS), METRICS],
            atol=2e-8,
            rtol=3e-9,
        )


def run(sample, y, folder, seal, draws=DRAWS):
    assert seal["fixed"]["local_direction"] == evidence()
    with np.load(DEST) as f:
        np.testing.assert_array_equal(sample["ts"], f["ts"])
        np.testing.assert_array_equal(sample["names"], f["names"])
        p, u, v = f["coefficients"], f["u"], f["v"]
    cal = np.asarray(read(HERE / "dependence_fit.json")["scale"])
    forecast = []
    for seed in SEEDS:
        with np.load(PRED / f"continued_{seed}.npz") as f:
            forecast.append((f["p"].astype(float), f["s"] * cal, f["f"], f["r"]))
    raw, keep = records(sample, y, forecast, u, v, p)
    blocks = Blocks(sample["ts"], sample["q"], draws=draws)
    d, byseed = intervals(blocks, raw, keep)
    reconcile(folder, d, byseed)
    table(folder / "local_direction_scores.csv", d)
    table(folder / "local_direction_members.csv", byseed)
