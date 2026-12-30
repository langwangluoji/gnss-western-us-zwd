"""Station-blind, reference-only coastal baselines. No evaluation-year reads."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np

import coast_audit as audit

HERE = Path(__file__).resolve().parent / "coast"
DESIGN = HERE / "dev_design.json"
LOCK = "99045f7c36b804093cc39dd739ac236615dda475d11a2410868c357f1594eb28"


def read_csv(path):
    with path.open("r", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def locked():
    raw = DESIGN.read_bytes()
    if hashlib.sha256(raw).hexdigest() != LOCK:
        raise ValueError("Unregistered coastal baseline")
    return json.loads(raw)


def check_split(cfg, coords):
    roles = ("reference", "development", "reserved")
    sites = [i for role in roles for i in cfg[role]]
    if len(set(sites)) != len(sites) or set(sites) != set(coords):
        raise ValueError("Physical site overlap or changed network")
    cells = {}
    for role in roles:
        for i in cfg[role]:
            cell = tuple(np.floor(2*np.asarray(coords[i])))
            if cells.setdefault(cell, role) != role:
                raise ValueError("Spatial cell split across roles")


def read_label(site, year, cfg, *, scoring=False):
    if scoring:
        ok = site in cfg["development"] and year == 2018
    else:
        ok = site in cfg["reference"] and year in audit.YEARS
    if not ok:
        raise PermissionError("Invalid station/year role")
    name = f"height/{site}-{year}.json"
    raw = (audit.PRIVATE / name).read_bytes()
    expected = {r["file"]:r["sha256"] for r in read_csv(HERE/"sources.csv")}
    if hashlib.sha256(raw).hexdigest() != expected[name]:
        raise ValueError("File changed after quality audit")
    return audit.height(raw, site, year)[0]


def bay_geometry():
    import shapefile
    import shapely as sh
    from shapely.ops import transform
    from pyproj import Transformer
    box = sh.box(-77.36, 36.67, -75.61, 39.71)
    with zipfile.ZipFile(audit.PRIVATE / audit.ZIP) as archive:
        buf = io.BytesIO(archive.read("GSHHS_shp/f/GSHHS_f_L1.shp"))
    with shapefile.Reader(shp=buf) as reader:
        polygons = [sh.clip_by_rect(sh.Polygon(item.points), *box.bounds)
                    for item in reader.iterShapes(bbox=box.bounds)]
    water = box - sh.union_all(sh.make_valid(polygons))
    bay = next(p for p in sh.get_parts(water) if p.contains(sh.Point(-76.25, 38.70)))
    project = Transformer.from_crs(4326, 32618, always_xy=True).transform
    return transform(project, bay), project


def water_paths(bay, queries, refs, step):
    """Shortest paths through a single water component. Report each shore offset."""
    from scipy import ndimage, sparse
    from scipy.spatial import cKDTree
    import shapely as sh
    core = bay.buffer(-.71*step)
    x0, y0, x1, y1 = core.bounds
    x, y = np.arange(x0, x1, step), np.arange(y0, y1, step)
    labels, n = ndimage.label(sh.contains_xy(core, x[None, :], y[:, None]))
    if not n:
        raise ValueError("Water geometry is empty")
    mask = labels == 1 + np.argmax(np.bincount(labels.ravel())[1:])
    jj, ii = np.nonzero(mask)
    idx = np.full(mask.shape, -1, dtype=int)
    idx[mask] = np.arange(len(jj))
    rows, cols, lengths = [], [], []
    for dj, di in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        inside = (jj + dj < len(y)) & (ii + di >= 0) & (ii + di < len(x))
        edge = idx[jj[inside]+dj, ii[inside]+di]
        rows.append(np.flatnonzero(inside)[edge >= 0])
        cols.append(edge[edge >= 0])
        lengths.append(np.full(len(rows[-1]), np.hypot(dj, di)*step))
    graph = sparse.csr_matrix((np.concatenate(lengths), (np.concatenate(rows), np.concatenate(cols))),
                              shape=(len(jj),len(jj)))
    kd = cKDTree(np.column_stack([x[ii], y[jj]]))
    dq, q = kd.query(queries)
    dr, r = kd.query(refs)
    costs = sparse.csgraph.dijkstra(graph, directed=False, indices=q)[:, r]
    if not np.isfinite(costs).all():
        raise ValueError("Water path missing")
    return costs + dq[:, None] + dr[None, :], dq, dr


def geometry(cfg):
    coords = {r["site"]: (float(r["lon"]),float(r["lat"])) for r in read_csv(HERE/"catalogue.csv")
              if r["connected"] == "1"}
    check_split(cfg, coords)
    bay, project = bay_geometry()
    q, r = [np.array([project(*coords[i]) for i in cfg[role]]) for role in ("development", "reference")]
    chord = np.linalg.norm(q[:,None,:]-r[None,:,:],axis=-1)
    water, dq, dr = water_paths(bay, q, r, 250)
    coarse, cq, cr = water_paths(bay, q, r, 500)
    rows = []
    for i,j in np.ndindex(water.shape):
        rows.append(dict(query=cfg["development"][i], reference=cfg["reference"][j],
                         chord_m=round(chord[i,j], 2), path250_m=round(water[i,j], 2),
                         path500_m=round(coarse[i,j], 2), snap_q250_m=round(dq[i], 2),
                         snap_r250_m=round(dr[j], 2), snap_q500_m=round(cq[i], 2),
                         snap_r500_m=round(cr[j], 2)))
    audit.table(HERE/"dev_paths.csv", rows)
    return chord, water


def harmonics(ntrain, ndev, refs, speeds):
    if len(refs) != ntrain:
        raise ValueError("Only fit-period reference observations may enter the harmonic fit")
    phase = np.deg2rad(np.asarray(speeds)[None, :]*np.arange(ntrain+ndev)[:,None])
    basis = np.column_stack((np.ones(len(phase)), np.sin(phase), np.cos(phase)))
    coefficients = []
    for ref in refs.T:
        use = np.isfinite(ref)
        beta, _, rank, _ = np.linalg.lstsq(basis[:ntrain][use],ref[use],rcond=None)
        if rank < basis.shape[1]:
            raise ValueError("Harmonic fit rank deficient")
        coefficients.append(beta)
    return basis[ntrain:] @ np.stack(coefficients, axis=1)


def idw(values, distances):
    weights = np.maximum(distances, 1000.)**-2
    denom = np.isfinite(values) @ weights.T
    total = np.nan_to_num(values, nan=0.).astype(float) @ weights.T
    return np.divide(total, denom, out=np.full_like(total, np.nan), where=denom>0)


def predict(current, clock, t, h, chord, water):
    y = current[t].astype(float)
    return dict(tide=idw(clock[t+h], water), chord=idw(y,chord), water=idw(y,water),
                water_plus_tide_change=idw(y+(clock[t+h]-clock[t]),water))


def scores(cfg, times, preds, labels):
    rows, macro = [], []
    for h,methods in preds.items():
        valid = np.isfinite(labels[times+h])
        for pred in methods.values():
            valid &= np.isfinite(pred)
        seasons = ((np.datetime64("2018-01-01T00")+times.astype("timedelta64[h]"))
                   .astype("datetime64[M]").astype(int)%12)//3
        for name, pred in methods.items():
            errs = pred-labels[times+h]
            station = []
            for j,site in enumerate(cfg["development"]):
                mask = valid[:,j]
                quarters = np.bincount(seasons[mask],minlength=4)
                if mask.sum()<120 or not quarters.all():
                    raise ValueError("Development coverage insufficient")
                rmse = float(np.sqrt(np.mean(np.square(errs[mask,j]))))
                station.append(rmse)
                rows.append(dict(lead=h,model=name,site=site,n=int(mask.sum()),
                                 rmse_m=round(rmse,9),**{f"q{k+1}":int(v) for k,v in enumerate(quarters)}))
            drop = [np.mean(np.delete(station,j)) for j in range(len(station))]
            macro.append(dict(lead=h,model=name,n=int(valid.sum()),macro_m=round(float(np.mean(station)),9),
                              omit_min_m=round(float(min(drop)),9),omit_max_m=round(float(max(drop)),9)))
    return rows,macro


def main():
    cfg = locked()
    chord, water = geometry(cfg)
    reference = lambda year: np.column_stack([read_label(i,year,cfg) for i in cfg["reference"]])
    fit = np.concatenate([reference(y) for y in cfg["fit_years"]])
    current = reference(cfg["dev_year"])
    clock = harmonics(len(fit),len(current),fit,list(cfg["tide_cycles_degrees_per_hour"].values()))
    t = np.arange(cfg["issue_lags"], len(current)-max(cfg["leads"]))
    preds = {h: predict(current,clock,t,h,chord,water) for h in cfg["leads"]}
    if not np.array_equal(preds[0]["water"],preds[0]["water_plus_tide_change"],equal_nan=True):
        raise ValueError("Zero lead inconsistency")
    labels = np.column_stack([read_label(i,2018,cfg,scoring=True) for i in cfg["development"]])
    rows,macro = scores(cfg,t,preds,labels)
    audit.table(HERE/"dev_station.csv",rows)
    audit.table(HERE/"dev_macro.csv",macro)
    for name in cfg["models"]:
        series = [r["macro_m"] for r in macro if r["model"] == name]
        print(name,series[0],np.mean(series[1:]),series[-1])


if __name__ == "__main__":
    main()
