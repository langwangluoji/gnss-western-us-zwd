"""The 12-day reporting gap as an observed-pattern sensitivity experiment."""

import numpy as np
import pandas as pd
import torch
from snapshot import HERE, info, MANIFEST, METHODS, ORIGIN, INPUT
from daily import sha
from compare import windows
from forecast import Model, setup, reference_data
from probability import intervals, read
from spec import BANDS, Case, YEARS
from state import state
from separation import climatology
from verification import Panel, eligibility, statistics, averages, collapse

GAP = 12
FROM = 13
CORRECTED = ("split", "gru")


def suppress(f):
    """Apply a separate trailing instrument outage to every issue after Jan 13."""
    assert GAP == 12 and FROM == 13
    a = f["bank"].copy()
    # Features that depend on today's conditions all see an empty network.
    a[:, :, :5] = 0.0
    u = f["bank"][:, :, 0]
    a[FROM:, :, 4] = ((u[1:-12].astype("f8") + u[:-13]) / 7.0).astype("f4")
    aux = np.zeros_like(f["aux"])
    aux[..., -1] = np.log1p(2000 / 30)
    return dict(
        f,
        bank=a,
        aux=aux,
        density=np.zeros_like(f["density"]),
        tail=np.zeros_like(f["tail"]),
        ref_count=np.zeros_like(f["ref_count"]),
    )


def delayed(m, c):
    z, h, r, q, o = reference_data(c)
    n = len(c.info()["origins"])
    assert n == len(o)
    raw = setup(z, h, r, q, o)
    f = suppress(raw)
    result = dict(m.results(f, z, h, r, q, METHODS, 2022))
    for k in ["season", "harmonic"]:
        np.testing.assert_allclose(result[k][FROM:], c.read(k)[FROM:], atol=2e-4)
    np.testing.assert_allclose(
        result["split"][FROM:, :, :3], result["harmonic"][FROM:, :, :3], atol=2e-4
    )
    replay = []
    for j in (FROM, 114, 245):
        t = o[j]
        zz, hh = z[: t + 1].copy(), h[: t + 1].copy()
        zz[-GAP:] = hh[-GAP:] = np.nan
        q0 = q.iloc[::13].reset_index(drop=True)
        check = state(zz, hh, r, q0, np.array([t]), o[0])
        check.update(climatology(check, zz[: o[0]], r, q0))
        for k, pred in m.results(check, zz, hh, r, q0, METHODS, 2022):
            err = np.abs(result[k][j, ::13] - pred[0])
            assert np.isfinite(err).all() and err.max() < 0.005, (j, k, err.max())
            replay.append(
                dict(year=c.year, offset=j, method=k, n=err.size, max_mm=err.max())
            )
    return result, replay


def verify(c, delayed, law):
    p = Panel(c)
    scope = slice(FROM, p.n)
    y = p.yday[scope]
    ok = p.valid[scope]
    labels = p.yband[scope]
    count = p.count[scope]
    eligible = eligibility(y, p.nobs)
    scale = averages(windows(p.scale)[scope], ok, count)
    base = {k: c.read(k)[scope] for k in METHODS}
    shifted = base["season"].copy()
    shifted[..., : 90 - GAP] = c.read("split")[FROM - GAP : p.n - GAP, :, GAP:]
    preds = {**base, "shifted": shifted}
    preds.update({k + "_gap": delayed[k][scope] for k in CORRECTED})
    for k, x in preds.items():
        val = averages(x, ok, count)
        summary = collapse(statistics(val, labels, eligible))
        for j, label in enumerate(BANDS):
            row = dict(year=c.year, method=k, endpoint=label)
            row.update(
                {
                    key: summary[key][j]
                    for key in ("sites", "records", "mae", "rmse", "bias")
                }
            )
            if k in ("split", "split_gap"):
                for level in [50, 90]:
                    lo, hi = intervals(law, label, val[..., j], scale[..., j], level)
                    hit = (labels[..., j] >= lo) & (labels[..., j] <= hi)
                    keep = eligible[..., j]
                    n = keep.sum(0)
                    a = (hit & keep).sum(0)
                    row["cover" + str(level)] = (a[n > 0] / n[n > 0]).mean()
            yield row


def run():
    from freeze import require_seal
    from forecast import model_version

    require_seal()
    assert info(MANIFEST)["model"] == model_version()
    assert sha(INPUT) == info(HERE / "reference.json")["cache"]
    assert GAP == ORIGIN - info(HERE / "reference.json")["last"]
    m = Model()
    law = read("split")
    rows, replay = [], []
    for year in YEARS:
        c = Case("original", year)
        d, a = delayed(m, c)
        replay.extend(a)
        rows.extend(verify(c, d, law))
        print(year, max(r["max_mm"] for r in a), flush=True)
    df = pd.DataFrame(rows)
    assert df.groupby(["year", "endpoint"]).records.nunique().eq(1).all()
    cols = ["rmse", "mae", "bias", "cover50", "cover90"]
    summary = df.groupby(["method", "endpoint"], as_index=False)[cols].mean()
    print(
        summary.pivot(index="endpoint", columns="method", values="rmse")
        .round(4)
        .to_string()
    )
    for name, data in [
        ("years", df),
        ("summary", summary),
        ("cutoff", pd.DataFrame(replay)),
    ]:
        data.to_csv(HERE / f"delay_{name}.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    torch.set_num_threads(2)
    run()
