"""Source and coverage receipts, separating archive metadata from post-seal extraction."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from acquire import NG
from daily import HERE, OUT, RAW, sha, stations
from products import destinations, digest_list, listing
from recent2026 import ROLES, recorded
from soundings import archive
from verification import save_table


def archives():
    for role in ["prior", "references", "sealed", "transfer"]:
        names, years = listing(role)
        rows = digest_list(role)
        for station in names:
            for year in years:
                yield rows[station, year]
    extra = recorded()
    for role in ROLES:
        ids, _ = listing(role)
        for station in ids:
            yield extra[role + "26", station]


def check_file(record):
    key = record.copy()
    status = str(key["status"])
    if status not in ("200", "404"):
        raise ValueError((key["role"], key["site"], key["year"], status))
    path = NG / key["role"] / f"{key['site']}.{key['year']}.trop.zip"
    if status == "404":
        assert not path.exists()
        assert int(key["bytes"]) == 0 and not key["sha256"]
    else:
        assert path.stat().st_size == int(key["bytes"])
        assert sha(path) == key["sha256"]
    return key


def sources():
    with ThreadPoolExecutor(3) as pool:
        files = list(pool.map(check_file, archives()))
    rows = pd.DataFrame(files)
    rows["year"] = rows.year.astype(int)
    assert not rows.duplicated(["role", "site", "year"]).any()
    assert len(rows) == 182 * 19 + 322 * 5
    rows = rows.sort_values(["role", "site", "year"])
    save_table(rows, "input_ngl", HERE)
    print(rows.groupby(["role", "status"]).size().to_dict(), flush=True)
    # Hash only the original compressed files; no test record is decompressed here.
    cas = []
    for st in stations("test").station:
        path = RAW / (st.lower() + ".pwv.gz")
        cas.append(
            dict(station=st, year=2021, raw_sha256=sha(path), bytes=path.stat().st_size)
        )
    save_table(pd.DataFrame(cas), "input_replay", HERE)
    public = json.loads((OUT / "extra/igra_input.json").read_bytes())
    assert len(public) == 19
    for item in public:
        assert sha(archive(item["site"])) == item["sha256"]
    save_table(pd.DataFrame(public), "input_igra", HERE)
    citations = pd.read_csv(OUT / "station_pages/citations.csv")
    assert set(citations.station) == set(rows.site) and citations.station.is_unique
    for record in citations.itertuples():
        if record.page_status == 200:
            assert (
                sha(OUT / "station_pages" / (record.station + ".html")) == record.sha256
            )
        elif record.page_status != 404:
            raise ValueError("unresolved citation page")
    save_table(citations, "station_citations", HERE)
    print(
        len(cas),
        len(public),
        len(citations),
        int(citations.station_doi.notna().sum()),
        flush=True,
    )


def quality(held):
    if held:
        from freeze import require_seal

        require_seal()
    roles = (
        ["prior", "references", "references26"]
        if not held
        else ["sealed", "transfer", "sealed26", "transfer26"]
    )
    rows = []
    outputs = []
    for tag in roles:
        path, report = destinations(tag)
        data = pd.read_csv(report)
        assert not data.duplicated(["station", "year"]).any()
        outputs.append(dict(tag=tag, archive=sha(path), log=sha(report)))
        for y, g in data.groupby("year"):
            record = f"{tag}-{y}"
            cols = [
                "archive",
                "present",
                "available",
                "valid_samples",
                "valid_hours",
                "negative",
                "high",
                "bad_coord",
                "bad_format",
                "duplicate_epochs",
            ]
            a = g[cols].sum().astype(int).to_dict()
            assert a["available"] <= a["present"]
            q = g.through_november if y == 2026 else g.available
            rows.append(
                dict(
                    dataset=record,
                    year=y,
                    registered=len(g),
                    **a,
                    used_day_span=int(q.sum()),
                    eligible_years=int((q >= 180).sum()),
                )
            )
            if g.bad_format.sum() > 0:
                print(
                    "review format failures",
                    record,
                    int(g.bad_format.sum()),
                    flush=True,
                )
    suffix = "assessed" if held else "references"
    save_table(pd.DataFrame(rows), "qc_" + suffix, HERE)
    cas = ["cas_test"] if held else ["cas_hourly", "cas_reference"]
    for tag in cas:
        path, report = destinations(tag)
        outputs.append(dict(tag=tag, archive=sha(path), log=sha(report)))
        if held:
            a = pd.read_csv(report)
            b = pd.read_csv(HERE / "input_replay.csv")
            assert np.array_equal(a.id, b.station) and np.array_equal(
                a.sha256, b.raw_sha256
            )
    save_table(pd.DataFrame(outputs), "digests_" + suffix, HERE)
    print("checked processed sources", len(outputs), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--held", action="store_true")
    args = p.parse_args()
    if not args.held:
        sources()
    quality(args.held)
