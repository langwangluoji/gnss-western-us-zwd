"""Static receiver-to-sounding pairing, with no replacement of unavailable stations."""

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
J = HERE.parent / "20261225_pacific90"
sys.path.insert(0, str(J))
from pacific_frame import catalog
from archive_design import geo_km, H, X, RAW, sha, dump
from observations import frame
from spec import Case
from casework import Frame
from daily import OUT
from embargo import require_release
from freeze import require_seal

C = HERE.parent / "20261225_calendar90"
PREV = OUT.parent / "transfer90"
DIR = RAW / "match_instruments"
EVIDENCE = HERE / "evidence"
PERIOD = {"west": tuple(range(2022, 2026)), "east": tuple(range(2017, 2026))}
LEVELS = ((2, 25), (10, 50), (25, 100))


def source(k, y):
    assert y in PERIOD[k]
    return Case("balloon", y) if k == "west" else Frame(k, "sonde", y)


def soundings(k):
    if k == "west":
        return pd.read_csv(H / "sonde_sites.csv")
    return (
        pd.read_csv(X / "sonde_geometry.csv").query("region==@k").reset_index(drop=True)
    )


def verify_plan(k):
    require_release()
    require_seal()
    r = frame(k, "reference")
    s = soundings(k)
    planned = []
    for y in PERIOD[k]:
        case = source(k, y)
        d = case.info()
        assert np.array_equal(s.station.values, d["names"])
        assert set(d["refs"]) <= set(d["planned"]) <= set(r.station)
        planned.append(set(d["planned"]))
    keep = set.union(*planned)
    return s, r[r.station.isin(keep)].reset_index(drop=True)


def identify():
    omit = set()
    for p in (J, C):
        omit.update(pd.read_csv(p / "sites.csv", dtype={"station": str}).station)
    d = catalog()
    ok = (d.Dtbeg < "2018") & (d.Dtend >= "2025-01-01") & ~d.station.isin(omit)
    d = d[ok].sort_values("station").reset_index(drop=True)
    assert d.station.is_unique
    output = []
    for k in PERIOD:
        s, r = verify_plan(k)
        sep = cdist(geo_km(d), geo_km(r)).min(1)
        eligible = (sep > 2) & ~d.station.isin(set(r.station)).to_numpy()
        distances = cdist(geo_km(s), geo_km(d))
        for t, loc in zip(s.itertuples(), distances):
            dz = d.height.to_numpy() - t.height
            z = dict(
                region=k,
                sonde=t.station,
                sonde_height=t.height,
                eligible=int(eligible.sum()),
                nearest_km=float(loc[eligible].min()),
                receivers_in_model=len(r),
            )
            for limit, h in LEVELS:
                good = eligible & (loc <= limit) & (np.abs(dz) <= h)
                if good.any():
                    i = int(np.where(good, loc, np.inf).argmin())
                    choice = d.iloc[i]
                    z.update(
                        radius=limit,
                        receiver=choice.station,
                        km=loc[i],
                        height_delta=dz[i],
                        separation=sep[i],
                        lat=choice.lat,
                        lon=choice.lon,
                        height=choice.height,
                    )
                    break
            else:
                z.update(radius=0, receiver="")
            output.append(z)
    return pd.DataFrame(output)


def selected():
    assert (
        sha(HERE / "pairs.csv")
        == json.loads((HERE / "selection.json").read_bytes())["geometry"]
    )
    d = pd.read_csv(HERE / "pairs.csv", dtype={"receiver": str})
    return d[d.radius > 0].reset_index(drop=True)


def main():
    d = identify()
    assert len(d) == 32 and d.sonde.is_unique
    good = d[d.radius > 0]
    assert good.receiver.is_unique
    assert (good.separation > 2).all()
    p = HERE / "pairs.csv"
    raw = d.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
    if p.exists():
        assert p.read_bytes() == raw
    else:
        p.write_bytes(raw)
    n = {
        k: {
            str(t): int(((good.region == k) & (good.radius <= t)).sum())
            for t, h in LEVELS
        }
        for k in PERIOD
    }
    result = dict(
        geometry=sha(p),
        cumulative=n,
        protocol=sha(HERE / "protocol.json"),
        code=sha(Path(__file__)),
        sources={
            v.parent.name + "/" + v.name: sha(v)
            for v in [
                X / "release_receipt.json",
                H / "release_receipt.json",
                X / "sonde_geometry.csv",
                H / "sonde_sites.csv",
                C / "sites.csv",
                J / "sites.csv",
                OUT / "sources" / "nglllh",
                OUT / "sources" / "holdings",
            ]
        },
    )
    dump(result, HERE / "selection.json")
    print(n)
    print(
        good[["sonde", "receiver", "km", "height_delta", "separation"]]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
