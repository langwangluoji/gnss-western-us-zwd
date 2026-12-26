"""Read the published summary tables without importing any data or model modules."""

import csv
import hashlib
import json
import math
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent


def check(value, message):
    if not value:
        raise ValueError(message)


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def data(name):
    return json.loads((HERE / name).read_bytes())


def index(name, key, **filters):
    with (HERE / name).open(encoding="utf8", newline="") as stream:
        rows = [
            row for row in csv.DictReader(stream)
            if all(row[col] == value for col, value in filters.items())
        ]
    items = {row[key]: row for row in rows}
    check(len(rows) == len(items) > 0, name)
    return items


def equivalent(x, y):
    check(math.isclose(float(x), float(y), rel_tol=1e-8, abs_tol=1e-8), (x, y))


def verify():
    checks = data("checks.json")
    manifest = HERE.parent / "evaluation_seal.json"
    check(fingerprint(manifest) == data("release.json")["seal"], "Manifest mismatch")
    for filename, digest in checks["tables"].items():
        check(fingerprint(HERE / filename) == digest, filename)
    counts = index("coverage.csv", "lead", period="pooled", side="all")
    check(len(counts) == 7, "Missing leads")
    checked = data("record_check.json")
    check(sum(int(r["records"]) for r in counts.values()) == checked["n"], "Counts")
    check(checked["disagreements"] == 0, "Reparse mismatch")
    means = index("means.csv", "model", region="all")
    check(len(means) == 56, "Estimator count")
    for row in means.values():
        equivalent(row["future"], sum(float(row[f"h{k}"]) for k in range(1, 7)) / 6)
    print("Tables", len(checks["tables"]), "estimators", len(means))
    print("Eligible sites and records", counts["0"]["eligible120"], counts["0"]["eligible_records120"])
    for ep in ["now", "future"]:
        estimates = {k: float(v[ep]) for k, v in means.items()}
        ci = index("mean_ci.csv", "name", endpoint=ep, region="all", sampling="two_way")
        changes = {"111-" + k: estimates["111"] - estimates[k] for k in ["kriging", "wave", "attention"]}
        cube = ["".join(v) for v in product("01", repeat=3)]
        for pos, term in enumerate("GQH"):
            changes[term] = sum(
                estimates[k] - estimates[k[:pos] + "0" + k[pos+1:]] for k in cube if k[pos] == "1"
            ) / 4
        check({k for k, r in ci.items() if r["sim_lo"]} == set(changes), ep)
        print(ep, "graph", round(estimates["111"], 4))
        for key, value in changes.items():
            r = ci[key]
            equivalent(value, r["estimate"])
            span = float(r["critical"]) * float(r["se"])
            equivalent(value - span, r["sim_lo"])
            equivalent(value + span, r["sim_hi"])
            print(f"  {key:16} {value:7.3f} [{value - span:7.3f}, {value + span:7.3f}]")
        delta = [
            sum(estimates["1" + q + h] - estimates["0" + q + h] for h in "01") / 2
            for q in "01"
        ]
        equivalent(delta[1] - delta[0], ci["GQ"]["estimate"])
        print("  G by query scoring", [round(x, 4) for x in delta])


if __name__ == "__main__":
    verify()
