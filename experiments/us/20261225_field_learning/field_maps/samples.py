"""Issue four gridded examples with common innovations across covariance choices."""

from pathlib import Path
import io, sys
from time import monotonic
import numpy as np
import pandas as pd

DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR.parent))
from domain import HERE, STORE, read, digest, immutable, inputs, table, dump
from coherence_issue import parameters
from coherence import support, design, share, adjust
from innovations import trajectory
from likelihood import atoms, matrices
from field_draws import sample

LOCAL = STORE / "maps"


def spatial(M, mask, weights):
    a = atoms(M, mask)
    n = a.shape[-1]
    S = (weights @ a.reshape(len(a), -1)).reshape(7, n, n)
    S[:, np.arange(n), np.arange(n)] = 1
    return S


def run():
    assert not (STORE / "verification").exists()
    s = inputs()
    weights, b, models = parameters()
    meta = pd.read_csv(DIR / "map_estimates.csv", dtype={"model": str})
    model = LOCAL / "continued.npz"
    assert (meta[meta.model == "continued"].estimates == digest(model)).all()
    assert digest(LOCAL / "grid.npz") == read(DIR / "geometry.json")["grid"]
    with np.load(LOCAL / "grid.npz") as grid:
        ts = grid["ts"]
        q = grid["q"].astype(float)
        np.testing.assert_array_equal(ts, s["ts"][grid["idx"]])
    with np.load(model) as packet:
        mu, sd, r, f = [packet[k].astype(float) for k in ("p", "s", "r", "f")]
        np.testing.assert_array_equal(packet["ts"], ts)
    sd *= np.asarray(read(HERE / "dependence_fit.json")["scale"])
    L = np.linalg.cholesky(trajectory(f, r))
    mask = np.isfinite(s["z"][ts - int(s["start"])])
    g = s["g"].astype(float)
    data = design(support(g, q, mask), sd * np.diagonal(L, axis1=-2, axis2=-1))
    p = share(b, data, models["combined"])
    subset = np.random.default_rng(781).permutation(len(q))[:32]
    smaller = design(
        support(g, q[subset], mask),
        sd[:, subset] * np.diagonal(L[:, subset], axis1=-2, axis2=-1),
    )
    np.testing.assert_allclose(
        share(b, smaller, models["combined"]), p[:, subset], atol=1e-12
    )
    tic = monotonic()
    M = matrices(g, q)
    small = matrices(g, q[subset])
    n = len(q)
    rows = []
    records = []
    for i, valid in enumerate(mask):
        S = spatial(M, valid, weights)
        A = adjust(S[:, subset][:, :, subset], p[i, subset].T, b)
        B = adjust(spatial(small, valid, weights), p[i, subset].T, b)
        err = float(np.max(np.abs(A - B)))
        assert err < 1.0e-10 and np.linalg.eigvalsh(B).min() > 0.00999
        seed = 2026122550 + i
        rng = np.random.default_rng(seed)
        unit = rng.standard_normal((7, n, 8))
        common = rng.standard_normal((16, 8))
        items = sample(f[i], r[i], S, p[i], b, unit, common)
        values = {}
        for key, u in items.items():
            v = mu[i, :, :, None] + sd[i, :, :, None] * u
            assert np.isfinite(v).all() and v.shape == (n, 7, 8)
            values[key] = v.astype("f4")
            for h in range(7):
                rows.append(
                    dict(
                        case=i,
                        hour=int(ts[i]),
                        lead=h,
                        model=key,
                        draws=8,
                        grid=n,
                        mean_point=mu[i, :, h].mean(),
                        mean_sd=sd[i, :, h].mean(),
                        sample_average=v[:, h].mean(),
                        negative_fraction=(v[:, h] < 0).mean(),
                        standardized_rms=np.sqrt((u[:, h] ** 2).mean()),
                    )
                )
        buf = io.BytesIO()
        np.savez(buf, ts=ts[i], mu=mu[i], sd=sd[i], share=p[i], **values)
        file = LOCAL / f"draws_{i}.npz"
        immutable(file, buf.getvalue())
        records.append(
            dict(index=i, ts=int(ts[i]), rng=seed, sha=digest(file), restriction=err)
        )
        print(i, ts[i], err, round(monotonic() - tic, 1), flush=True)
        del S
    table(DIR / "map_summaries.csv", pd.DataFrame(rows))
    sources = (
        "coherence_fit.json",
        "field_draws.py",
        "coherence.py",
        "coherence_issue.py",
        "dependence_fit.json",
        "likelihood.py",
        "innovations.py",
    )
    dump(
        DIR / "map_samples.json",
        dict(
            cases=records,
            program=digest(__file__),
            inputs={k: digest(HERE / k) for k in sources},
            summary=digest(DIR / "map_summaries.csv"),
        ),
    )


if __name__ == "__main__":
    run()
