"""Support checks predeclared from reference outages. Keep issued paths unchanged."""

import argparse
from functools import lru_cache
import zipfile
import numpy as np
import pandas as pd
from archive_design import DOMAINS, HERE, sha
from calendar_inputs import ALL, geometry, annual_stop, stored, timeidx
from public_data import location
from products import read_ngl_file, xyz
from score_calendar import Evaluation, EVIDENCE
from issue_set import Trial, PROJECT
from regional_law import get, WINDOWS, LAWS, target_class, complete
from score_uncertainty import METRICS, metrics, site_mean
from compare import windows
from spec import BANDS
from verification import ENDPOINTS, save_table


@lru_cache(maxsize=42)
def ref(k, y):
    d = stored(k, "issues")
    lo = timeidx(f"{y}-01-01") - d["start"]
    hi = annual_stop(y) - d["start"]
    return d["z"][lo:hi]


def inventory():
    rows = []
    counts = []
    for k in DOMAINS:
        s = geometry(k, "reference")
        for y in ALL:
            a = ref(k, y)
            n = np.isfinite(a).sum(1)
            flag = n < 20
            mask = complete(a)
            counts.append(
                dict(
                    region=k,
                    year=y,
                    available=int(n.sum()),
                    low=int(flag.sum()),
                    minimum=int(n.min()),
                    median=np.median(n),
                    n_stations=len(s),
                    complete_sites=int(mask.any(0).sum()),
                    complete_paths=int(mask.sum()),
                    complete_origins=int(mask.any(1).sum()),
                )
            )
            if not flag.any():
                continue
            quality = np.full((len(a), len(s)), -1, "i4")
            for i, g in enumerate(s.itertuples()):
                p = location((k + "_reference", g.station, y))
                if not p.exists():
                    continue
                pos = xyz(g.lat, g.lon, g.height)
                with zipfile.ZipFile(p) as f:
                    for entry in f.infolist():
                        if entry.is_dir():
                            continue
                        j = int(entry.filename.split(".")[2]) - 1
                        if j >= len(a) or not flag[j]:
                            continue
                        v, t, _, _ = read_ngl_file(
                            f.read(entry), g.station.encode(), y, j + 1, pos
                        )
                        assert not t[0] and np.isfinite(v) == np.isfinite(a[j, i])
                        quality[j, i] = t[2]
            for j in np.where(flag)[0]:
                h = quality[j]
                assert (h >= 18).sum() == n[j]
                rows.append(
                    dict(
                        region=k,
                        year=y,
                        doy=j + 1,
                        date=str(
                            pd.Timestamp(f"{y}-01-01") + pd.Timedelta(days=int(j))
                        )[:10],
                        absent=int((h < 0).sum()),
                        less_than_18_hours=int(((h >= 0) & (h < 18)).sum()),
                        valid=int(n[j]),
                        total=len(h),
                        eligible_issue=int(j < len(a) - 90),
                    )
                )
    for nm, d in [("ref_availability", counts), ("reference_outages", rows)]:
        p = HERE / (nm + ".csv")
        b = pd.DataFrame(d).to_csv(index=False, lineterminator="\n").encode()
        if p.exists():
            assert p.read_bytes() == b
        else:
            p.write_bytes(b)
        print(nm, len(d), sha(p), flush=True)


def reassess(p, grids):
    fixed = p.pred(PROJECT)
    codes = target_class(p.f)
    centers = p.band(fixed)
    scales = p.band(windows(p.scale))
    support = complete(p.y)
    out = []
    for j, key in enumerate(WINDOWS):
        k = ENDPOINTS.index(key)
        mask = p.keep()[..., k]
        d = mask.sum()
        assert d > 0
        types = codes[np.where(mask)[1]]
        y = p.yband[..., k][mask]
        mu = centers[..., k][mask]
        sd = scales[..., k][mask]
        counts = p.count[..., k][mask]
        low, high = BANDS[key]
        days = high - low + 1
        assert np.all(counts >= 0.8 * days)
        for law in LAWS:
            if law == "strata":
                v = np.full((d, len(METRICS)), np.nan)
                for t in np.unique(types):
                    select = types == t
                    v[select] = metrics(
                        y[select], mu[select], sd[select], grids[law][t, j]
                    )
            else:
                v = metrics(y, mu, sd, grids[law][j])
            assert np.isfinite(v).all()
            out.append(
                dict(
                    panel=p.case.region,
                    year=p.year,
                    endpoint=key,
                    law=law,
                    complete_sites=int(support.any(0).sum()),
                    complete_paths=int(support.sum()),
                    sites=int(mask.any(0).sum()),
                    paths=int(d),
                    incomplete=int((counts < days).sum()),
                    **dict(zip(METRICS, site_mean(v, mask))),
                )
            )
    return out


def by_availability(p):
    ref_count = np.isfinite(ref(p.case.region, p.year)).sum(1)[: p.n]
    out = []
    for low in (False, True):
        flag = (ref_count < 20) == low
        if not flag.any():
            continue
        for tag in ["calendar", "season", "early", "dynamic", "split", "persistence"]:
            x = p.band(p.pred(tag))
            for key in ("D1", "D1-7", "D1-30", "D31-90"):
                j = ENDPOINTS.index(key)
                valid = p.keep()[..., j] & flag[:, None]
                e = (x[..., j] - p.yband[..., j])[valid]
                if not len(e):
                    continue
                out.append(
                    dict(
                        panel=p.case.region,
                        year=p.year,
                        model=tag,
                        endpoint=key,
                        low=int(low),
                        starts=int(flag.sum()),
                        sites=int(valid.any(0).sum()),
                        observations=len(e),
                        pooled_rmse=np.sqrt((e * e).mean()),
                        pooled_bias=e.mean(),
                    )
                )
    return out


def score():
    rows = []
    sparse = []
    for k in DOMAINS:
        for yr in ALL:
            c = Trial(k, yr)
            p = Evaluation(c)
            rows.extend(reassess(p, get(c)))
            sparse.extend(by_availability(p))
        print("supported means", k, flush=True)
    save_table(pd.DataFrame(rows), "observed_days", EVIDENCE)
    save_table(pd.DataFrame(sparse), "issue_support", EVIDENCE)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["inventory", "score"])
    a = p.parse_args()
    inventory() if a.action == "inventory" else score()
