"""Verify common ground-level fields against the Zheng et al. public release."""

import hashlib
import os
import subprocess
import time
from pathlib import Path

import pandas as pd
import requests
from daily import HERE, OUT, dump, sha

URL = "https://zenodo.org/api/records/5854312/files/data.rar/content"
MD5 = "7da2dda0cf81f0cc96c8dcde7e6d8d0d"
SIZE = 793549824
ZO = OUT / "release2019"
ARCH = ZO / "data.rar"


def fetch():
    ZO.mkdir(exist_ok=True)
    tmp = ZO / "data.rar.partial"
    if not ARCH.exists():
        start = tmp.stat().st_size if tmp.exists() else 0
        with tmp.open("ab") as dst:
            while start < SIZE:
                end = min(start + 8388608, SIZE) - 1
                for i in range(5):
                    try:
                        with requests.get(
                            URL,
                            headers={"Range": f"bytes={start}-{end}"},
                            timeout=(25, 120),
                        ) as r:
                            if r.status_code == 429:
                                time.sleep(90.0)
                            r.raise_for_status()
                            if (
                                r.status_code != 206
                                or r.headers.get("Content-Range")
                                != f"bytes {start}-{end}/{SIZE}"
                            ):
                                raise ValueError("byte range not honoured")
                            assert len(r.content) == end - start + 1
                            dst.write(r.content)
                            dst.flush()
                            break
                    except (requests.RequestException, ValueError, AssertionError) as e:
                        if i == 4:
                            raise
                        print(type(e).__name__, start, i, flush=True)
                        time.sleep(5 + 5 * i)
                start = end + 1
                print("Zenodo", start, SIZE, flush=True)
        with tmp.open("rb") as h:
            assert hashlib.file_digest(h, "md5").hexdigest() == MD5
        os.replace(tmp, ARCH)
    with ARCH.open("rb") as h:
        assert hashlib.file_digest(h, "md5").hexdigest() == MD5
    return ARCH


def read(name):
    a = pd.read_csv(
        name,
        usecols=["Unnamed: 0", "LAT", "LON", "ELV", "ZWD", "ZHD", "ZTD"],
        parse_dates=[0],
    )
    return a.drop_duplicates("Unnamed: 0").set_index("Unnamed: 0")


def compare():
    path = fetch()
    # Extract exactly the nominated scientific data files present in the distribution.
    candidates = pd.read_csv(HERE / "local_input.csv")
    local = [f"data/{a.year}/{a.station}_met" for a in candidates.itertuples()]
    names = (
        subprocess.check_output(["tar", "-tf", str(path)]).decode("utf-8").splitlines()
    )
    wanted = [n for n in local if n in names]
    assert wanted
    subprocess.run(["tar", "-xf", str(path), "-C", str(ZO), *wanted], check=True)
    results = []
    for r, entry in zip(candidates.itertuples(), local):
        upload = Path("data") / entry
        assert sha(upload) == r.sha256
        y = read(upload)
        rec = dict(
            station=r.station,
            year=r.year,
            n_local=len(y),
            available=int(entry in wanted),
        )
        if rec["available"]:
            public = ZO / entry
            yy = read(public)
            merged = y.index.intersection(yy.index)
            diff = (y.loc[merged] - yy.loc[merged]).abs()
            rec.update(
                public_sha256=sha(public),
                n_release=len(yy),
                n_common=len(merged),
                zwd_max_abs=diff.ZWD.max(),
                n_equal_zwd=int((diff.ZWD < 1.0e-6).sum()),
                n_equal_all=int((diff.max(axis=1) < 1.0e-6).sum()),
            )
        results.append(rec)
    frame = pd.DataFrame(results)
    frame.to_csv(HERE / "zenodo_station_check.csv", index=False)
    report = dict(
        doi="10.5281/zenodo.5854312",
        source=URL,
        md5=MD5,
        bytes=SIZE,
        sha256=sha(ARCH),
        locally_provided_station_years=len(frame),
        release_overlap=len(wanted),
        validated_fields=[
            "latitude",
            "longitude",
            "reference_height",
            "ZWD",
            "ZHD",
            "ZTD",
        ],
        tolerance=1.0e-6,
        equal_all=int(frame.n_equal_all.sum()),
        equal_zwd=int(frame.n_equal_zwd.sum()),
        matched=int(frame.n_common.sum()),
        max_zwd=float(frame.zwd_max_abs.max()),
        local=int(frame.n_local.sum()),
    )
    dump(report, HERE / "zenodo_summary.json")
    print(report, flush=True)


if __name__ == "__main__":
    compare()
