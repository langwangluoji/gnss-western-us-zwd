"""Crosswalk the separate NGL source lists. All relative paths refer to the workspace."""

import hashlib
import json
from pathlib import Path

import pandas as pd

Z = Path(__file__).resolve().parent
EXP = Z.parent
BASE = Z.parents[2]
GF = BASE / "artifacts/ground_field_v2"
A = GF / "horizon90"
O = A / "unified"
H = EXP / "20261224_horizon90"
S = EXP / "20261224_prospective"
X = EXP / "20261225_transfer90"
C = EXP / "20261225_calendar90"
J = EXP / "20261225_pacific90"
W = EXP / "20261225_window_skill"
G = EXP / "20261225_sonde_matching"
Y = EXP / "20261225_matched_networks"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_bytes())


def stable(out, data):
    assert isinstance(data, bytes) and b"\r\n" not in data
    if out.exists():
        if out.read_bytes() != data:
            raise ValueError("A previously saved record differs: " + out.name)
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
    return digest(out)


def write(out, data):
    return stable(
        out,
        (
            json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        ).encode(),
    )


def table(out, d):
    return stable(
        out, d.to_csv(index=False, lineterminator="\n", float_format="%.12g").encode()
    )


def read(path):
    return pd.read_csv(
        path,
        dtype={"station": str, "site": str, "receiver": str},
        keep_default_na=False,
    )


def identifiers():
    original = read(H / "input_ngl.csv")
    old = read(H / "station_citations.csv")
    assert old.station.is_unique and set(original.site) == set(old.station)
    mapping = {k: set() for k in old.station}
    for s in old.station:
        mapping[s].add("western")
    for source, label in ((X, "transfer"), (C, "calendar"), (J, "pacific")):
        f = read(source / "sites.csv")
        for s in f.station:
            mapping.setdefault(s, set()).add(label)
    for s in read(G / "pairs.csv").receiver:
        if s:
            mapping.setdefault(s, set()).add("matching")
    # Additional panels also reuse earlier references. Membership here means source list only.
    assert all(len(s) == 4 and s.isalnum() for s in mapping)
    return {s: " | ".join(sorted(a)) for s, a in sorted(mapping.items())}


def ledgers():
    return {
        "western": [H / "input_ngl.csv"],
        "transfer": [X / (s + "_sources.csv") for s in ("history", "stream", "target")],
        "calendar": [C / (s + "_sources.csv") for s in ("before", "issues", "targets")],
        "pacific": [J / (s + "_sources.csv") for s in ("reference", "target")],
        "matching": [G / "receiver_sources.csv"],
    }


def sources():
    values = []
    for name, files in ledgers().items():
        for q in files:
            d = read(q).rename(columns={"site": "station", "role": "group"})
            assert set(d.status).issubset({200, 404})
            assert d[d.status == 200].sha256.str.fullmatch("[0-9a-f]{64}").all()
            d["panel"] = name
            d["source"] = q.name
            values.append(
                d[
                    [
                        "station",
                        "year",
                        "group",
                        "status",
                        "bytes",
                        "sha256",
                        "panel",
                        "source",
                    ]
                ]
            )
    t = pd.concat(values, ignore_index=True)
    assert set(t.station) == set(identifiers())
    return t
