"""Select only complete crossed panels from the original finite roster.

An estimate uses logged wall times and completed update counts. No loss,
model error, forecasts or verification data participate. The fixed trainer,
initialization checks, checkpoints and schedule in replicate.py are unmodified.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import product
from statistics import median
from math import ceil, floor
import argparse
import re

from domain import HERE, WORK, STORE, digest, dump, read
import replicate as requested

FILE = HERE / "replicate_capacity.json"
POLICY = HERE / "replicate_capacity_plan.json"
END = datetime(2026, 12, 26, 8, 50, tzinfo=timezone.utc)
START = datetime(2026, 12, 25, 23, tzinfo=timezone.utc)
RESERVE = 900
OVERHEAD = 85
ORDER = requested.ORDER
BASE = ("111", "110", "101", "011", "attention")
PANELS = (46, 28, 24, 22, 20, 18, 16, 14, 12, 10)
QUEUES = {
    "pathway": ("delta_off", "local_off", "cap168", "cap336", "shared_gate"),
    "route_fit": ("route_edge", "route_node", "route_shared_edge", "route_shared"),
}


@dataclass(frozen=True)
class Panel:
    count: int

    def __post_init__(self):
        if self.count not in PANELS:
            raise ValueError("No complete panel for this size")

    @property
    def initial(self):
        return requested.INITIAL if self.count == 46 else ORDER

    @property
    def cells(self):
        return tuple(product(self.initial, ORDER))

    @property
    def arch(self):
        if self.count >= 28:
            return requested.ARCH
        shortlist = (*BASE, "001", "000")[: (self.count - 10) // 2]
        return tuple(k for k in requested.ARCH if k in shortlist)

    @property
    def jobs(self):
        jobs = tuple(
            (k, i, j)
            for k, i, j in requested.experiments()
            if i in self.initial and (k in self.arch or k in requested.LOSS)
        )
        assert len(jobs) == len(set(jobs)) == self.count
        return jobs

    def assignment(self, quota):
        if sum(quota) != self.count or min(quota) < 0:
            raise ValueError("Invalid worker allocation")
        ordered = self.jobs
        return ordered[: quota[0]], ordered[quota[0] :]


COMPLETE = Panel(46)


def choose(hours, timing):
    """Hours remaining and two dictionaries of duration and unfinished units."""
    rate = median([v for row in timing for v in row["seconds_per_thousand"]])
    fit = ceil(26 * rate + OVERHEAD)
    capacity = [
        max(
            0, floor((hours * 3600 - RESERVE) / fit - row["outstanding_thousands"] / 26)
        )
        for row in timing
    ]
    if len(capacity) != 2 or sum(capacity) < min(PANELS):
        raise ValueError("Insufficient time for the objective comparisons")
    n = max(k for k in PANELS if k <= sum(capacity))
    # Approximate equal finish times subject to two discrete capacities.
    gap = (timing[1]["outstanding_thousands"] - timing[0]["outstanding_thousands"]) / 26
    n0 = min(n, capacity[0], max(0, n - capacity[1], round((n + gap) / 2)))
    assert 0 <= n - n0 <= capacity[1]
    return dict(
        count=n,
        seconds_per_thousand=rate,
        seconds_per_fit=fit,
        capacity=capacity,
        assigned=[n0, n - n0],
    )


def elapsed(line, allowed):
    # Format of training progress: ctime, architecture, seed, update, ...,
    # validation array closed with '] ', then elapsed seconds.
    prefix = line.split(maxsplit=8)
    if len(prefix) != 9 or prefix[5] not in allowed or prefix[6] not in ("17", "42"):
        return None
    if not prefix[7].isdigit():
        return None
    end = re.search(r"\]\s+(\d+(?:\.\d+)?)\s*$", prefix[-1])
    if not end:
        return None
    steps = int(prefix[7])
    if steps % 1000 or not 1000 <= steps <= 26000:
        raise ValueError("Unknown log interval")
    return (prefix[5], int(prefix[6]), steps // 1000), float(end.group(1))


def timing(lines, name):
    tags = QUEUES[name]
    seq = list(product(tags, ORDER, range(1, 27)))
    records = [r for line in lines if (r := elapsed(line, tags))]
    if len(records) < 20 or seq[: len(records)] != [x for x, _ in records]:
        raise ValueError("Missing or repeated timing interval")
    intervals = [x for _, x in records[-20:]]
    assert all(z > 0 for z in intervals)
    return dict(
        queue=name,
        completed_thousands=len(records),
        outstanding_thousands=len(seq) - len(records),
        seconds_per_thousand=intervals,
    )


def document(time, records):
    assert time.tzinfo is not None
    seconds = (END - time).total_seconds()
    selection = choose(seconds / 3600, records)
    plan = Panel(selection["count"])
    for i, (name, tags) in enumerate(QUEUES.items()):
        v = records[i]
        assert v["queue"] == name and len(v["seconds_per_thousand"]) == 20
        assert v["completed_thousands"] + v["outstanding_thousands"] == 52 * len(tags)
    return dict(
        utc=time.isoformat(),
        target=END.isoformat(),
        remaining_seconds=seconds,
        trainer_inputs=records,
        allocation=selection,
        order=list(ORDER),
        initial=list(plan.initial),
        architectures=list(plan.arch),
        reserve=RESERVE,
        overhead=OVERHEAD,
        jobs=[
            [list(row) for row in work]
            for work in plan.assignment(selection["assigned"])
        ],
        rule=digest(POLICY),
        original=digest(requested.PLAN),
        source={
            k: digest(HERE / k)
            for k in (
                "replicate_capacity.py",
                "replicate_subset.py",
                "replicate.py",
                "replicate_train.py",
                "replicate_check.json",
            )
        },
    )


def active():
    record = read(FILE)
    when = datetime.fromisoformat(record["utc"])
    assert 0 <= (when - START).total_seconds() <= 1200
    assert record == document(when, record["trainer_inputs"])
    return Panel(record["allocation"]["count"])


def record(commit=False):
    if (STORE / "verification").exists() or (HERE / "evaluation_seal.json").exists():
        raise RuntimeError("Predictions sealed")
    stamp = datetime.now(timezone.utc).replace(microsecond=0)
    records = []
    for name in QUEUES:
        data = (WORK / (name + ".log")).read_bytes()
        encoding = "utf-16" if data[:2] == b"\xff\xfe" else "utf-8-sig"
        records.append(timing(data.decode(encoding).splitlines(), name))
    info = document(stamp, records)
    print(info["utc"], info["remaining_seconds"], info["allocation"], flush=True)
    if not commit:
        return
    assert not FILE.exists() and 0 <= (stamp - START).total_seconds() <= 1200
    assert digest(requested.LOCK) == read(HERE / "replicate_check.json")["lock"]
    for row in requested.experiments():
        assert not requested.group(*row).exists()
    dump(FILE, info)
    print(active(), digest(FILE))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    record(args.freeze)
