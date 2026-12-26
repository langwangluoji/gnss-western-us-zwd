"""Fixed 2019 replication panel by layout. Descriptive site and pair-level effects."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

from domain import HERE, digest, read, table
from dev_statistics import dev_data, get, direct
from replicate import group, LOSS, LOCK
from replicate_capacity import active
from replicate_scores import augment
from resampling import ENDPOINTS


def local_score(y, error, i, j):
    dy = y[:, i] - y[:, j]
    e = error[:, i] - error[:, j]
    np.testing.assert_array_equal(np.isfinite(e), np.isfinite(dy))
    ok = np.isfinite(dy)
    assert ok.any()
    return int(ok.sum()), np.sqrt(np.mean(e[ok]**2)), np.mean((dy[ok]+e[ok])**2)/np.mean(dy[ok]**2)


def member(tag, init, order, ts, labels):
    if init == order and tag not in LOSS:
        return get(tag, init, ts, labels)[0]
    d = group(tag, init, order)
    rec = read(d / "receipt.json")
    assert (rec["init"], rec["sampler"], rec["steps"], rec["arm"]) == (init, order, 26000, tag)
    assert rec["lock"] == digest(LOCK)
    for name, key in [("errors.npz", "dev"), ("log.jsonl", "curve"), ("final.pt", "weights")]:
        assert digest(d / name) == rec[key]
    with np.load(d / "errors.npz") as pack:
        np.testing.assert_array_equal(pack["origins"], ts)
        np.testing.assert_array_equal(pack["layouts"], labels)
        return pack["errors"]


def rows_for(arch_only=False):
    panel = active()
    ts, q, y, labels = dev_data()
    y = y.astype(float)
    layouts = np.flatnonzero([s.endswith("_0.2") for s in labels])
    assert len(layouts) == 3 and len(panel.arch) == 7 and len(panel.cells) == 4
    cells = [(tag, u, o) for tag in panel.arch for u, o in panel.cells]
    if not arch_only:
        cells.extend((k, seed, seed) for seed in (17,42) for k in [*LOSS, "marginal"])
    i, j = np.triu_indices(len(q), 1)
    distance = pdist(q[:, :2].astype(float))*1000
    enough = np.isfinite(y[:,:,0]).sum(0) >= 120
    rows = []
    for tag, init, order in cells:
        errs = member(tag, init, order, ts, labels)
        np.testing.assert_array_equal(np.isfinite(errs), np.broadcast_to(np.isfinite(y), errs.shape))
        for layout, x in zip(layouts, direct(errs)[layouts]):
            e = errs[layout, :, :, 0].astype(float)
            measures = {}
            for r in (25,150):
                ix = (distance <= r) & (distance > 0) & enough[i] & enough[j]
                count, rmse, ratio = local_score(y[:,:,0], e, i[ix],j[ix])
                measures.update({f"pairs{r}":count, f"pair{r}":rmse, f"ratio{r}":ratio})
            rows.append(dict(tag=tag,init=init,order=order,layout=labels[layout],**dict(zip(ENDPOINTS,x)),**measures))
    return pd.DataFrame(rows)


def compare(data):
    panel = active()
    fields = ["now","future","pair25","pair150"]
    rows=[]
    for (i,o,l), part in data.groupby(["init","order","layout"]):
        frame = part.set_index("tag")
        assert frame.index.is_unique
        contrasts = augment({tag:frame.loc[tag,fields].to_numpy(float) for tag in panel.arch})
        for tag, v in contrasts.items():
            if tag not in panel.arch:
                rows.append(dict(init=i,order=o,layout=l,contrast=tag,**dict(zip(fields,v))))
    assert len(rows)==72
    return pd.DataFrame(rows)


def reconcile(data):
    original = pd.read_csv(HERE/"replicate_dev.csv", dtype={"model":str})
    losses = pd.read_csv(HERE/"replicate_loss.csv", dtype={"model":str})
    avg = data.groupby(["tag","init","order"])[ENDPOINTS].mean()
    for (k, i, o), score in avg.iterrows():
        df = losses[losses.seed==o] if k in (*LOSS,"marginal") else original[(original.init==i)&(original.order==o)]
        line = df[(df.density==20)&(df.model==k)]
        assert len(line)==1
        np.testing.assert_allclose(score, line[ENDPOINTS].to_numpy()[0], atol=1e-9,rtol=0)
    assert len(data)==120 and (data.pairs25==41041).all()


if __name__=="__main__":
    data=rows_for()
    reconcile(data)
    result=compare(data)
    table(HERE/"review_replication.csv",data)
    table(HERE/"review_replication_effects.csv",result)
    print(result.groupby("contrast")[["now","future","pair25","pair150"]].mean())
