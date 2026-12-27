"""Descriptive correlations for observed ZWD and prediction error on identical pairs."""
import hashlib
import numpy as np
import pandas as pd
from contrasts import panel, monthly, HERE, OLD, SEEDS, read, digest, errors, table, dump


def within(x, i, j, month):
    use = np.isfinite(x[0, :, i].T) & np.isfinite(x[0, :, j].T)
    _, _, a = monthly(np.where(use, x[..., i], np.nan), month, 6)
    ok, _, b = monthly(np.where(use, x[..., j], np.nan), month, 6)
    den = np.sqrt((a*a).sum(1) * (b*b).sum(1))
    return np.divide((a*b).sum(1), den, out=np.full_like(den, np.nan), where=den>0), ok.sum(0)


def run():
    source = read(HERE / "results_B/contrast_checks.json")
    freeze = read(HERE / "mean_freeze.json")
    ts, q, y, labels, keep, valid, density = panel()
    stamp = hashlib.sha256(b"".join(np.ascontiguousarray(a).tobytes()
                                   for a in (ts,q,keep,valid,y))).hexdigest()
    assert stamp == read(OLD / "spatial/inputs.json")["panel"] == source["panel"]
    assert freeze["selection"] == "111" and valid.sum()==29698
    month = ts.astype("datetime64[h]").astype("datetime64[M]")
    members = []
    for seed in SEEDS:
        key = f"111_{seed}"
        e, h = errors("111", seed, ts, labels, np.isfinite(y))
        assert h == source["inputs"][key]
        members.extend(e[density==182][:, :, keep])
    u,v = np.triu_indices(len(q), 1)
    dist = 1000 * np.linalg.norm(q[u,:2]-q[v,:2], axis=1)
    dz = 3000 * np.abs(q[u,2]-q[v,2])
    rows = []
    for lead in (0,6):
        x = np.concatenate([y[:,keep,lead][None],
                            np.stack(members)[...,lead]], axis=0).astype(float)
        x = np.where(valid, x, np.nan)
        for lo,hi in [(0,25),(25,75),(75,150),(150,250),(250,500)]:
            ix = (lo<dist) & (dist<=hi)
            corr, n = within(x, u[ix], v[ix], month)
            assert np.isfinite(corr[:,n>0]).all()
            for name,select in [("all", n>0),("lt500", dz[ix]<500),("ge500", dz[ix]>=500)]:
                use = select & (n>0)
                if not use.any():
                    continue
                m = corr[:,use].mean(1)
                rows.append(dict(lead=lead,lo=lo,hi=hi,height=name,pairs=use.sum(),
                    records=n[use].sum(), observed=m[0],error=m[1:].mean(),
                    error17=m[1:4].mean(),error42=m[4:].mean()))
    df = pd.DataFrame(rows)
    out = HERE / "results_E"
    table(out/"dependence.csv",df)
    dump(out/"dependence_checks.json",dict(panel=stamp,program=digest(HERE/"residual_pairs.py"),
         plan=digest(HERE/"dependence.json"),table=digest(out/"dependence.csv"),
         source=digest(HERE/"results_B/contrast_checks.json")))
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    run()
