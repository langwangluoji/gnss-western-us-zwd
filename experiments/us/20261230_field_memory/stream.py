"""Fixed-epoch top-k and mergeable summary. Synthetic state checks only."""
import argparse
import json
from pathlib import Path

import numpy as np


# One immutable sensor registry per experiment. Positions identify sources,
# not distinct numerical values or unique geographical locations.
EVENT = np.dtype([("source", "<i4"), ("hour", "<i8"), ("version", "<i4"), ("value", "<f4")])
SLOT = np.dtype([("key", "<u4"), ("value", "<f4")])
HEADER = np.dtype([("hour", "<i8"), ("width", "<u4"), ("sources", "<u4"),
                   ("capacity", "<u4"), ("used", "<u4")])
SUMMARY = np.dtype(("<i8", (2, 3)))  # counts and first two fixed-point moments
VERSION = np.dtype("<u2")          # zero denotes an unseen event
SCALE = 256
LIMIT = 1000


class RebuildRequired(ValueError):
    """The compressed state alone cannot implement this change."""


def ledger(sources, width, denominator):
    if min(sources, width) <= 0 or denominator not in (2, 4, 8):
        raise ValueError("expected positive grid and a supported budget")
    n = sources*width
    if n >= 2**32 or n*(LIMIT*SCALE)**2 > np.iinfo(np.int64).max:
        raise ValueError("grid exceeds key or accumulator range")
    common = HEADER.itemsize + n*VERSION.itemsize
    payload = 4*n
    limit = payload // denominator
    if limit < SUMMARY.itemsize:
        raise ValueError("summary exceeds payload budget")
    capacity = (limit-SUMMARY.itemsize) // SLOT.itemsize
    return dict(sources=sources, width=width, denominator=denominator,
                header=HEADER.itemsize, index=n*VERSION.itemsize,
                payload_cap=limit, summary=SUMMARY.itemsize, slots=capacity,
                slot_bytes=capacity*SLOT.itemsize, full_bytes=common+payload,
                total_cap=common+limit)


class Round:
    """All persistent per-round data live in one fixed-size packed array."""
    __slots__ = ("state",)

    def __init__(self, sources, width, hour, denominator):
        budget = ledger(sources, width, denominator)
        count = budget["slots"]
        dtype = np.dtype([("head", HEADER), ("versions", VERSION, (sources*width,)),
                          ("moments", SUMMARY), ("top", SLOT, (count,))])
        self.state = np.zeros((), dtype=dtype)
        self.state["head"] = (hour, width, sources, count, 0)
        if self.state.nbytes > budget["total_cap"]:
            raise MemoryError("budget exceeded")

    def retained(self):
        n = int(self.state["head"]["used"])
        return self.state["top"][:n].copy()

    def _rank(self, slots):
        # A deterministic placeholder for a frozen, pointwise selector.
        # Use exact integer scores. Smaller stable keys win ties.
        width = int(self.state["head"]["width"])
        key = slots["key"]
        score = np.rint(np.abs(slots["value"].astype(float))*SCALE).astype(np.int64)
        score -= (key % width).astype(np.int64)
        order = np.lexsort((key, -score))[:len(self.state["top"])]
        self.state["top"][:len(order)] = slots[order]
        self.state["head"]["used"] = len(order)

    def ingest(self, batch):
        """Commit a packet atomically. Same (source,hour,version) means same payload."""
        if batch.dtype != EVENT or batch.ndim != 1:
            raise TypeError("expected a vector of EVENT records")
        if len(batch) == 0:
            return
        head = self.state["head"]
        source = batch["source"].astype(np.int64)
        width, n, hour = (int(head[k]) for k in ("width", "sources", "hour"))
        if np.any((source < 0) | (source >= n)):
            raise ValueError("unknown source")
        if np.any((batch["hour"] > hour) | (batch["hour"] <= hour-width)):
            raise RebuildRequired("outside the fixed window")
        values, version = batch["value"], batch["version"]
        if not np.isfinite(values).all() or np.any(np.abs(values) > LIMIT):
            raise ValueError("invalid value")
        if np.any((version <= 0) | (version > np.iinfo(VERSION).max)):
            raise ValueError("invalid event version")
        keys = source*width + (hour-batch["hour"])
        ids, first, back = np.unique(keys, return_index=True, return_inverse=True)
        if np.any(version[first][back.ravel()] != version):
            raise RebuildRequired("competing versions in packet")
        seen = self.state["versions"][ids]
        if np.any((seen != 0) & (seen != version[first])):
            raise RebuildRequired("version changed")
        take = first[seen == 0]
        if not len(take):
            return
        keep = np.empty(len(take), dtype=SLOT)
        keep["key"] = keys[take]
        keep["value"] = values[take]
        z = np.rint(values[take].astype(float)*SCALE).astype(np.int64)
        moments = np.column_stack((np.ones_like(z), z, z*z))
        self._rank(np.concatenate((self.retained(), keep)))
        np.add.at(self.state["moments"], source[take] % 2, moments)
        self.state["versions"][keys[take]] = version[take]

    def merge_disjoint(self, other):
        """Combine two summaries only if all source/hour keys are disjoint."""
        fields = ("hour", "width", "sources", "capacity")
        if any(self.state["head"][f] != other.state["head"][f] for f in fields):
            raise RebuildRequired("different round or capacity")
        a, b = self.state["versions"], other.state["versions"]
        if np.any((a != 0) & (b != 0)):
            raise RebuildRequired("overlapping summaries require event-level replay")
        self._rank(np.concatenate((self.retained(), other.retained())))
        np.maximum(a, b, out=a)
        self.state["moments"] += other.state["moments"]

    def advance(self, hour):
        if hour != self.state["head"]["hour"]:
            raise RebuildRequired("new cutoff requires external replay, not cached recovery")

    def probe(self, dtype):
        """Diagnostic readout of both representations. No forecast is fitted."""
        count, total, square = self.state["moments"].astype(dtype).T
        n = np.maximum(count, dtype(1))
        v = self.retained()["value"].astype(dtype)
        slot_mean = v.mean() if len(v) else dtype(0)
        return np.concatenate((total/n/SCALE, square/n/SCALE**2, [slot_mean]))


def records(sources, width, hour, seed):
    rng = np.random.default_rng(seed)
    key = np.arange(sources*width)
    key = rng.permutation(key[rng.random(len(key)) < .84])
    batch = np.empty(len(key), dtype=EVENT)
    batch["hour"] = hour - key % width
    batch["source"] = key // width
    batch["value"] = rng.integers(-512, 513, size=len(key))/SCALE
    batch["version"] = 1
    return batch


def compare(sources, width, denominator, batch, hour):
    def load(batches):
        obj = Round(sources, width, hour, denominator)
        for block in batches:
            obj.ingest(block)
        return obj

    full = load([batch])
    chunks = np.array_split(batch, 11)
    left, right = np.array_split(batch, 2)
    merged = load([right])
    merged.merge_disjoint(load([left]))
    variants = dict(reverse=load([batch[::-1]]), split=load(chunks),
                    reverse_blocks=load(chunks[::-1]), merged=merged,
                    replay=load([left, right, left]), duplicate=load([np.repeat(batch, 2)]))
    for name, variant in variants.items():
        if variant.state.tobytes() != full.state.tobytes():
            raise ArithmeticError(name)
    result = ledger(sources, width, denominator)
    measured = full.state.nbytes
    if measured != sum(result[k] for k in ("header", "index", "summary", "slot_bytes")):
        raise ArithmeticError("packed size mismatch")
    result.update(unique_events=len(batch), used=len(full.retained()), actual_bytes=measured,
                  bytes_fraction=measured/result["full_bytes"], cases=list(variants),
                  identical=len(variants))
    for dtype in (np.float32, np.float64):
        d = [np.max(abs(v.probe(dtype)-full.probe(dtype))) for v in variants.values()]
        result["max_abs_" + dtype.__name__] = float(max(d))
    return result


def verify():
    rows = []
    for n, width in [(16, 13), (182, 337)]:
        data = records(n, width, 1000, 271)
        for den in (8, 4, 2):
            rows.append(compare(n, width, den, data, 1000))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    results = verify()
    path = Path(__file__).resolve().parent / "stream/checks.json"
    if args.write:
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(results, indent=2, allow_nan=False)+"\n", encoding="utf8")
    if results != json.loads(path.read_bytes()):
        raise ValueError("changed stream results")
    for row in results:
        print(row["sources"], row["width"], row["denominator"], row["slots"],
              row["actual_bytes"], row["full_bytes"], row["identical"], row["unique_events"])
