"""Public NOAA NCEI IGRA soundings. Retain only the 2019 slice for analysis."""

import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

root = Path("artifacts/ground_field_v2/sonde19")
raw = root / "noaa"
url = "https://www.ncei.noaa.gov/pub/data/igra/data/"
ids = "72274 72381 72393 72493 72572 72597 72694 72786 72797 74612".split()


def get(st):
    key = "USM000" + st
    file = f"{key}-data.txt.zip"
    path = raw / file
    dest = raw / (key + ".txt")
    if dest.exists() and dest.stat().st_size:
        return
    if not path.exists() or not zipfile.is_zipfile(path):
        tmp = path.with_suffix(".part")
        subprocess.run(
            [
                "curl.exe",
                "-fsSL",
                "--retry",
                "3",
                "--retry-all-errors",
                "--max-time",
                "600",
                "-o",
                str(tmp),
                url + "data-por/" + file,
            ],
            check=True,
        )
        assert zipfile.is_zipfile(tmp)
        tmp.replace(path)
    with zipfile.ZipFile(path) as archive, archive.open(file[:-4]) as stream:
        # Search in blocks so no other years enter the analysis.
        buf = b""
        for chunk in iter(lambda: stream.read(2**20), b""):
            buf = (
                (buf + chunk)[-(2**21) :] if b" 2019 " not in buf[:64] else buf + chunk
            )
            start = buf.find(b"#" + key.encode() + b" 2019 ")
            if start >= 0:
                buf = buf[start:]
                stop = buf.find(b"#" + key.encode() + b" 2020 ")
                if stop >= 0:
                    buf = buf[:stop]
                    break
            else:
                buf = buf[-64:]
    assert buf.startswith(b"#") and all(
        x[13:17] == b"2019" for x in buf.splitlines() if x.startswith(b"#")
    )
    dest.write_bytes(buf)
    print(st, len(buf), flush=True)


if __name__ == "__main__":
    raw.mkdir(exist_ok=True, parents=True)
    subprocess.run(
        [
            "curl.exe",
            "-fsSL",
            "--retry",
            "2",
            "-o",
            str(raw / "format.txt"),
            url + "igra2-data-format.txt",
        ],
        check=True,
    )
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(get, ids))
