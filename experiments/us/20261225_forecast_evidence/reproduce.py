"""Read-only cross-study checks using only the Python standard library.

Running this program does not fit a model, fetch archives, unseal a study,
update any result file, or evaluate the prospective observations.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
from collections import defaultdict
from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path
from statistics import fmean

Z = Path(__file__).resolve().parent
US = Z.parent
REPO = US.parents[1]
H = US / "20261224_horizon90"
S = US / "20261224_prospective"
X = US / "20261225_transfer90"
C = US / "20261225_calendar90"
J = US / "20261225_pacific90"
F = US / "20261225_stable_cycle"
U = US / "20261225_recentered_response"
W = US / "20261225_window_skill"
Y = US / "20261225_matched_networks"
G = US / "20261225_sonde_matching"
A = Z / "seasonal_robustness" / "evidence"
STUDIES = (H, X, C, J, F, U)
MEANS = ("D1-30", "D1-90")
FIVE = ("D30", "D90", *MEANS, "D31-90")


class Disagreement(ValueError):
    """An input or a displayed calculation cannot be reconciled."""


def require(test, context):
    if not test:
        raise Disagreement(str(context))


def close(actual, expected, context, tol=3.0e-8):
    a, b = float(actual), float(expected)
    require(
        math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol,
        f"{context} ({a:.12g} compared with {b:.12g})",
    )


def obj(file):
    return json.loads(file.read_bytes())


@lru_cache(None)
def rows(file):
    with file.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def where(file, **kw):
    return [r for r in rows(file) if all(r[k] == str(v) for k, v in kw.items())]


def one(file, **kw):
    matches = where(file, **kw)
    require(len(matches) == 1, (file.name, kw, len(matches)))
    return matches[0]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def safe_path(root, name):
    p = (root / name).resolve()
    require(root.resolve() in p.parents, f"Path outside root: {name}")
    return p


def checked_file(file, key, length=None):
    if length is not None:
        require(file.stat().st_size == int(length), file.name)
    h = hashlib.sha256()
    with file.open("rb") as f:
        for buf in iter(lambda: f.read(2**20), b""):
            h.update(buf)
    require(h.hexdigest() == key, f"File has changed: {file.name}")
    return file.stat().st_size


def text_digest(file, expected):
    data = file.read_bytes()
    if digest(data) != expected:
        # A checkout can convert the recorded line endings in either direction.
        # Historical Git objects and numerical files always require exact bytes.
        lf = data.replace(b"\r\n", b"\n")
        require(
            digest(lf) == expected or digest(lf.replace(b"\n", b"\r\n")) == expected,
            f"Source differs from the seal: {file}",
        )


def git_objects(queries):
    """Read exactly the requested blobs. No network access or checkout."""
    data = subprocess.check_output(
        ["git", "--no-lazy-fetch", "cat-file", "--batch"],
        cwd=REPO,
        input="".join(q + "\n" for q in queries).encode(),
    )
    offset = 0
    for query, expected in queries.items():
        end = data.index(b"\n", offset)
        header = data[offset:end].split()
        require(len(header) == 3 and header[1] == b"blob", f"Blob unavailable: {query}")
        offset = end + 1
        n = int(header[-1])
        require(
            digest(data[offset : offset + n]) == expected, f"Historical digest: {query}"
        )
        offset += n + 1
    require(offset == len(data), "Unused cat-file output")


def snapshot(history=False):
    report = {}
    unique = set()
    for folder in STUDIES:
        receipt = obj(folder / "release_receipt.json")
        seal = folder / "seal.json"
        summary = obj(seal)
        key = receipt.get("seal_sha256", receipt.get("seal"))
        text_digest(seal, key)
        commit = receipt["commit"]
        require(re.fullmatch("[0-9a-f]{40}", commit), commit)
        pre = next(
            summary[k] for k in ["utc", "timestamp", "closed_utc"] if k in summary
        )
        require(
            datetime.fromisoformat(pre) <= datetime.fromisoformat(receipt["utc"]),
            folder.name,
        )
        field = {H: "sha256", X: "hashes"}.get(folder, "sources")
        files = summary[field]
        unique.update(files)
        queries = {commit + ":" + seal.relative_to(REPO).as_posix(): key}
        for name, h in files.items():
            require(not any(c in name for c in "\r\n:"), name)
            text_digest(safe_path(REPO, name), h)
            queries[commit + ":" + name] = h
        if history:
            git_objects(queries)
        report[folder.name] = {"commit": commit, "source_entries": len(files)}
    return dict(
        releases=report, distinct_files=len(unique), historical_blobs_checked=history
    )


def summaries(folder, annual, pooled, years, filters, keys=("model", "endpoint")):
    grouped = defaultdict(list)
    for r in where(folder / annual, **filters):
        grouped[tuple(r[k] for k in keys)].append(r)
    out = {}
    for r in rows(folder / pooled):
        k = tuple(r[c] for c in keys)
        require(k not in out, ("duplicate", pooled, k))
        out[k] = r
    require(grouped, annual)
    for key, group in grouped.items():
        require(sorted(int(r["year"]) for r in group) == list(years), key)
        for field in ("rmse", "mae", "bias", "mse"):
            close(
                fmean(float(r[field]) for r in group),
                out[key][field],
                (annual, key, field),
            )
    return out, len(grouped)


def consecutive(passed):
    n = 0
    for ok in passed:
        if not ok:
            break
        n += 1
    return n


def western():
    h = H / "evidence"
    score = {}
    counts = {}
    for kind in ("windows", "daily"):
        score[kind], counts[kind] = summaries(
            h,
            kind + "_original_years.csv",
            kind + "_summary.csv",
            range(2022, 2026),
            dict(region="original", period="main", mode="standard", sample="pair"),
            ("region", "model", "endpoint"),
        )

    def value(m, e, k="windows"):
        return float(score[k][("original", m, e)]["rmse"])

    passed = []
    for i in range(1, 91):
        e = "D" + str(i)
        success = []
        for base in ("season", "persistence"):
            r = one(
                h / "block_daily.csv",
                baseline=base,
                model="split",
                mode="combined",
                region="original",
                block=90,
                endpoint=e,
            )
            close(
                value(base, e, "daily") - value("split", e, "daily"),
                r["gain"],
                ("daily", base, e),
            )
            wins = sum(float(r["y" + str(y)]) > 0 for y in range(2022, 2026))
            require(wins == int(r["wins"]), ("wins", base, e))
            success.append(float(r["simultaneous_low"]) > 0 and wins >= 3)
        passed.append(all(success))
    main = {}
    for e in FIVE:
        annual = where(
            h / "windows_original_years.csv",
            model="split",
            region="original",
            period="main",
            mode="standard",
            sample="pair",
            endpoint=e,
        )
        r = one(
            h / "block_windows.csv",
            endpoint=e,
            region="original",
            model="split",
            baseline="season",
            mode="combined",
            block=90,
        )
        gain = value("season", e) - value("split", e)
        close(gain, r["gain"], ("gain", e))
        lower, upper = map(float, (r["simultaneous_low"], r["simultaneous_high"]))
        close((lower + upper) / 2, gain, ("simultaneous", e))
        require(int(r["replicates"]) == 3999 and len(annual) == 4, e)
        main[e] = dict(
            site_years=sum(int(a["sites"]) for a in annual),
            starts=sum(int(a["records"]) for a in annual),
            hold=value("persistence", e),
            season=value("season", e),
            split=value("split", e),
            gain=round(gain, 8),
            interval=[lower, upper],
        )
    terms = {}
    for r in rows(W / "western" / "summary.csv"):
        q = [float(r[k]) for k in ("early_self", "early_cross", "later_added")]
        close(sum(q), r["total"], "RMSE identity")
        close(
            sum(q[:2]),
            float(r["baseline_rmse"]) - float(r["front_only_rmse"]),
            "first week",
        )
        close(q[2], float(r["front_only_rmse"]) - float(r["model_rmse"]), "added tail")
        close(
            sum(float(r[c]) for c in ("cross_to_14", "cross_15_30", "cross_31_90")),
            q[1],
            "cross product",
        )
        if (r["panel"], r["cutoff"], r["support"], r["baseline"], r["model"]) == (
            "original",
            "7",
            "standard",
            "season",
            "split",
        ):
            ep = "D1-" + r["length"]
            close(main[ep]["gain"], sum(q), ("main decomposition", ep))
            require(int(r["valid_starts"]) == main[ep]["starts"], ep)
            terms[ep] = q
    require(set(terms) == set(MEANS), "missing first-week decomposition")
    cutoff = rows(H / "cutoff_audit.csv")
    maxdiff = max(float(r["max_mm"]) for r in cutoff)
    require(maxdiff < 0.005, "prefix test failed")
    hourly = {
        m: float(
            one(h / "hourly_summary.csv", region="sealed", lead_h=6, method=m)["rmse"]
        )
        for m in ["model", "hold"]
    }
    return dict(
        endpoints=main,
        day1={m: value(m, "D1", "daily") for m in ["season", "persistence", "split"]},
        daily_horizon=consecutive(passed),
        hour6=hourly,
        terms=terms,
        prefix_values=sum(int(r["positions"]) * int(r["leads"]) for r in cutoff),
        prefix_max_mm=maxdiff,
        annual_cells=counts,
    )


def networks():
    y = Y / "evidence"
    lists, n = summaries(
        y,
        "annual.csv",
        "panels.csv",
        range(2017, 2026),
        {},
        ("study", "region", "model", "endpoint"),
    )
    ids = {(k[0], k[1]) for k in lists}
    require(len(ids) == 11, "Missing regional list")
    seasons = where(Z / "separation.csv", kind="target")
    require(ids == {(r["study"], r["region"]) for r in seasons}, "Geographic lists")
    require(
        all(int(r["source_pool_within_2km"]) == 0 for r in seasons),
        "Target near a source",
    )
    out = {}
    for population, family in [("regions", "windows"), ("pacific", "pacific")]:
        by_key = {}
        sample = where(y / "windows.csv", population=population)
        for r in sample:
            k = r["model"], r["endpoint"]
            regions = defaultdict(list)
            for step, name in ids:
                if population == "regions" or step == "pacific":
                    regions[name].append(float(lists[(step, name, *k)]["rmse"]))
            require(len(regions) == (9 if population == "regions" else 4), population)
            by_key[k] = fmean(fmean(q) for q in regions.values())
            close(by_key[k], r["rmse"], (population, k))
        gains = {}
        family_rows = where(y / "intervals.csv", mode="combined", family=family)
        require(len(family_rows) == (28 if population == "regions" else 4), family)
        for r in family_rows:
            e = r["endpoint"]
            d = by_key[r["baseline"], e] - by_key[r["model"], e]
            close(d, r["gain"], (family, e, r["model"]))
            if r["model"] == "short" and r["baseline"] == "season" and e in MEANS:
                yr = defaultdict(lambda: defaultdict(float))
                for obs in where(y / "annual.csv", endpoint=e):
                    if population == "pacific" and obs["study"] != "pacific":
                        continue
                    sign = {"season": 1, "short": -1}.get(obs["model"], 0)
                    if not sign:
                        continue
                    mult = sum(
                        name == obs["region"]
                        and (population == "regions" or step == "pacific")
                        for step, name in ids
                    )
                    yr[obs["year"]][obs["region"]] += sign * float(obs["rmse"]) / mult
                yearly = [fmean(v.values()) for v in yr.values()]
                close(d, fmean(yearly), ("year wins", family, e))
                wins = sum(x > 0 for x in yearly)
                require(wins == int(r["positive"]), ("signs", family, e))
                gains[e] = dict(
                    gain=round(d, 9),
                    positive_years=wins,
                    interval=[float(r["sim_low"]), float(r["sim_high"])],
                )
        require(set(gains) == set(MEANS), population)
        out[population] = gains
    x = X / "evidence"
    out["late_gru"] = {}
    for region in ("east_target", "japan_target"):
        sel = dict(endpoint="D31-90", panel=region)

        def value(m):
            matches = where(x / "annual.csv", **sel, model=m)
            require(len(matches) == 9, (region, m))
            return fmean(float(r["rmse"]) for r in matches)

        gain = value("season") - value("gru")
        close(
            gain,
            one(
                x / "primary_intervals.csv",
                **sel,
                baseline="season",
                model="gru",
                mode="combined",
                block=90,
            )["gain"],
            region,
        )
        out["late_gru"][region] = round(gain, 9)
    return dict(targets=sum(int(r["targets"]) for r in seasons), list_cells=n, **out)


def robustness():
    out = {}
    for panel in ["western", "nine_regions"]:
        family = where(A / "intervals.csv", panel=panel, mode="combined")
        require(len(family) == 22, panel)
        effects = defaultdict(dict)
        for r in family:
            e = r["endpoint"]

            def value(m):
                a = where(
                    A / "annual.csv",
                    panel=panel,
                    support="standard",
                    model=m,
                    endpoint=e,
                )
                require(len(a) == (4 if panel == "western" else 9), (panel, m, e))
                return fmean(float(row["rmse"]) for row in a)

            diff = value(r["baseline"]) - value(r["model"])
            close(diff, r["gain"], ("seasonal", panel, e))
            if r["contrast"] == "early":
                effects[e][r["background"]] = round(diff, 9)
        require(
            set(effects) == set(MEANS) and all(len(d) == 4 for d in effects.values()),
            panel,
        )
        out[panel] = dict(effects)
    contrasts = {}
    for e in MEANS:
        sel = dict(model="short", panel="nine_regions", support="standard", endpoint=e)
        changes = one(
            Z / "calendar_changes" / "evidence" / "differences.csv",
            **sel,
            lag=0,
            selection="all",
        )
        fields = ("season_skill", "change_skill", "interaction_fraction")
        parts = {k: float(changes[k]) for k in fields}
        net = 1 - float(changes["model_sq"]) / float(changes["target_sq"])
        close(sum(parts.values()), net, ("annual interaction", e))
        close(net, changes["model_skill"], ("net skill", e))
        age = Z / "data_age" / "evidence" / "annual_mean.csv"
        ref = one(age, **sel, delay=12)
        for r in where(age, **sel):
            close(
                float(ref["rmse"]) - float(r["rmse"]),
                r["gain_over_12"],
                ("age", e, r["delay"]),
            )
        contrasts[e] = dict(
            parts,
            net_skill=net,
            aged_gain={
                i: float(one(age, **sel, delay=i)["gain_over_12"])
                for i in [0, 1, 3, 7, 12]
            },
        )
    return dict(matched=out, changes=contrasts)


def profiles():
    count = rows(Z / "launch_check" / "counts.csv")
    n = {
        k: sum(int(r[k]) for r in count)
        for k in ("supplied", "accepted", "paired_launches")
    }
    historical = obj(H / "zenodo_summary.json")
    require(
        n["supplied"] == historical["local"]
        and historical["equal_zwd"] == historical["matched"],
        "Zenodo correspondence",
    )
    require(
        n["accepted"] <= n["supplied"] and n["paired_launches"] % 2 == 0,
        "Layer accounting",
    )
    checked = 0
    local = Z / "launch_check" / "annual.csv"
    for r in where(local, period="local"):
        match = {k: r[k] for k in ("source", "model", "year", "endpoint")}
        a = one(H / "audit" / "column_scores.csv", **match)
        for field in ("rmse", "mae", "bias", "records", "sites"):
            if not r[field] and not a[field]:
                continue
            close(r[field], a[field], ("column", match, field))
        checked += 1
    gains = {}
    for e in FIVE:

        def value(m):
            west = where(
                local, period="western", source="integral", endpoint=e, model=m
            )
            require(len(west) == 4, (e, m))
            v = fmean(float(t["rmse"]) for t in west)
            close(
                v,
                one(
                    H / "evidence" / "windows_summary.csv",
                    region="balloon",
                    model=m,
                    endpoint=e,
                )["rmse"],
                ("joined score", m, e),
            )
            return v

        model, season = value("split"), value("season")
        gain = season - model
        r = one(
            H / "evidence" / "block_windows.csv",
            region="balloon",
            model="split",
            baseline="season",
            mode="combined",
            block=90,
            endpoint=e,
        )
        close(gain, r["gain"], ("west sounding", e))
        gains[e] = dict(
            split=round(model, 9), season=round(season, 9), gain=round(gain, 9)
        )
    pressure = G / "pressure" / "evidence" / "forecast_summary.csv"
    for r in rows(pressure):
        close(
            sum(float(r[k + "_bias"]) for k in ("dry", "vertical", "remaining")),
            r["total_bias"],
            ("pressure", r["region"], r["endpoint"]),
        )
    r = one(pressure, region="west", limit=10, endpoint="D1-30")
    return dict(
        **n,
        matched_surface=historical["matched"],
        annual_rows=checked,
        western=gains,
        operator={
            k: float(r[k])
            for k in (
                "total_bias",
                "dry_bias",
                "vertical_bias",
                "remaining_bias",
                "total_rms",
                "remaining_rms",
            )
        },
    )


def dependence():
    h = H / "evidence"
    result = {}
    for r in where(h / "dependence.csv", region="original"):
        tp = r["template"]
        source = where(h / "dependence_years.csv", template=tp, region="original")
        total = sum(int(float(t["paths"])) for t in source)
        require(total == int(r["n"]) and len(source) == 4, tp)
        for k in [
            f"{e}_{m}"
            for e in (*MEANS, "D31-90")
            for m in ("crps", "cover90", "width90", "is90")
        ]:
            close(fmean(float(t[k]) for t in source), r[k], ("probability", tp, k))
        result[tp] = {e: float(r[e + "_cover90"]) for e in MEANS}
    require(len(result) == 4, "dependent templates")
    return dict(count=total, coverage=result)


def records():
    rep = Z / "replication"
    inventory = obj(rep / "inventory.json")
    stations = rows(rep / "stations.csv")
    doi = rows(rep / "attribution.csv")
    totals = dict(
        planned_sites=len(stations),
        sites_with_product=sum(int(r["downloaded_years"]) > 0 for r in stations),
        distinct_dois=len(set(r["doi"].lower() for r in doi)),
        dois_with_product=sum(int(r["downloaded_sites"]) > 0 for r in doi),
    )
    require(all(inventory[k] == v for k, v in totals.items()), "attribution totals")
    original = obj(S / "issue.json")
    secondary = obj(S / "age_issue.json")
    first, last = map(date.fromisoformat, original["prospective"])
    require(
        first.isoformat() == secondary["first"]
        and last.isoformat() == secondary["last"],
        "forecast dates",
    )
    issued = [
        datetime.fromisoformat(t["issued_utc"]).astimezone(timezone.utc)
        for t in (original, secondary)
    ]
    require(issued[0] < issued[1] and issued[1].date() < first, "issue timestamp")
    n = sum(p["stations"] for p in original["panels"] if p["record"] == "prospective")
    days = (last - first).days + 1
    require(
        days == 90
        and n * days
        == original["files"]["prospective_daily.csv"]["rows"]
        == secondary["files"]["age_daily.csv"]["rows"],
        "prospective counts",
    )
    ref = obj(S / "reference.json")
    require(
        ref["nominal_gap"] == secondary["gap"]
        and original["no_future_update"]
        and not secondary["labels_observed"],
        "issue conditions",
    )
    return dict(
        **totals,
        prospective=dict(
            issued_utc=original["issued_utc"],
            days=days,
            sites=n,
            last_input=ref["last_observation"],
            gap=ref["nominal_gap"],
            status_at_issue=original["verification"],
        ),
    )


def retained_files(local, aux):
    """Check products against the published byte digests, excluding target series."""
    result = defaultdict(lambda: {"files": 0, "bytes": 0})
    seen = set()

    def test(label, root, name, h, n=None):
        p = safe_path(root, name)
        require(p not in seen, ("repeated binary", name))
        total = checked_file(p, h, n)
        result[label]["files"] += 1
        result[label]["bytes"] += total
        seen.add(p)

    for row in rows(H / "frozen_outputs.csv"):
        test(
            "western", local / "horizon90", row["relative"], row["sha256"], row["bytes"]
        )
    for group in ("core", "response", "timing", "radius"):
        for row in rows(X / (group + "_forecast.csv")):
            sub = row["panel"] + "_" + row["year"]
            test(
                "transfer",
                local / "transfer90" / "issued",
                Path(sub) / row.get("file", "radius.npz"),
                row["sha256"],
                row["bytes"],
            )
    for file, place in [("issue.json", "forecast"), ("age_issue.json", "age_adjusted")]:
        for name, r in obj(S / file)["files"].items():
            test(
                "prospective",
                local / "prospective" / place,
                name,
                r["sha256"],
                r["bytes"],
            )
    for exp, root in [(C, aux), (J, aux / "pacific")]:
        for row in rows(exp / "issued.csv"):
            sub = row["region"] + "_" + row["year"]
            test(
                exp.name,
                root / "issued",
                Path(sub) / row["file"],
                row["sha256"],
                row["bytes"],
            )
    for file, place in [("law_grids", "distribution"), ("contrast_arrays", "contrast")]:
        for row in rows(C / (file + ".csv")):
            test(file, aux / place, row["file"], row["sha256"], row.get("bytes"))
    for row in rows(F / "files.csv"):
        test(
            "stable",
            aux / "stable_cycle" / "issued",
            Path(row["region"]) / row["name"],
            row["sha256"],
            row["size"],
        )
    for row in rows(U / "forecast_files.csv"):
        sub = row["region"] + "_" + row["year"]
        test(
            "center",
            aux / "center" / "forecasts",
            Path(sub) / row["name"],
            row["sha256"],
            row["bytes"],
        )
    return dict(result)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--history",
        action="store_true",
        help="Also verify blobs in the six local Git commits",
    )
    ap.add_argument(
        "--retained",
        type=Path,
        nargs=2,
        metavar=("ARTIFACT_ROOT", "AUXILIARY_ROOT"),
        help="Also read the two external sets of numerical products",
    )
    args = ap.parse_args()
    report = dict(
        snapshots=snapshot(args.history),
        western=western(),
        transfer=networks(),
        sensitivity=robustness(),
        soundings=profiles(),
        uncertainty=dependence(),
        records=records(),
    )
    if args.retained:
        report["retained"] = retained_files(*args.retained)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
