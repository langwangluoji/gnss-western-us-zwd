"""Post hoc summaries from released tables. No model, station series or forecasts."""
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "20261225_field_learning" / "evidence"
CUTS = [0, 25, 50, 100, 150, 300, 600, 1000, 5000]
BANDS = [f"km{i}_{j}" for i, j in zip(CUTS, CUTS[1:])]
SEEDS = ("17", "42")


def table(filename):
    expected = json.loads((DATA / "checks.json").read_bytes())["tables"][filename]
    raw = (DATA / filename).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Unverified table {filename}. Use LF line endings.")
    return csv.DictReader(io.StringIO(raw.decode("utf-8")))


def check(x, y):
    if not math.isclose(x, y, rel_tol=1e-8, abs_tol=1e-8):
        raise ValueError((x, y))


def increments():
    data = {}
    for r in table("increments_seed.csv"):
        if r["model"] not in ("111", "attention") or r["design"] != "space":
            continue
        if r["band"] not in BANDS + ["near"]:
            continue
        key = tuple(r[k] for k in ("center", "h", "seed", "band", "model"))
        if key in data:
            raise ValueError(key)
        mse = float(r["increment_rmse"]) ** 2
        check(mse, 2 * float(r["error_gamma"]))
        data[key] = int(r["records"]), mse
    check(len(data), 3 * 2 * len(SEEDS) * (len(BANDS) + 1) * 2)
    return data


def by_distance():
    data = increments()
    for center in ("raw", "station", "station_month"):
        for h in ("0", "6"):
            n, diff = {}, {}
            for band in BANDS + ["near"]:
                delta = {}
                for seed in SEEDS:
                    key = center, h, seed, band
                    ng, g = data[key + ("111",)]
                    na, a = data[key + ("attention",)]
                    check(na, ng)
                    check(n.setdefault(band, ng), ng)
                    delta[seed] = a - g
                diff[band] = delta
            check(n["near"], sum(n[b] for b in BANDS[:4]))
            for seed in (*SEEDS, "mean"):
                gains = {
                    b: n[b] * (mean(d.values()) if seed == "mean" else d[seed])
                    for b, d in diff.items()
                }
                check(gains["near"], sum(gains[b] for b in BANDS[:4]))
                total = sum(gains[b] for b in BANDS)
                nr = sum(n[b] for b in BANDS)
                for label, bands in (("0-150", BANDS[:4]), ("150-5000", BANDS[4:])):
                    count = sum(n[b] for b in bands)
                    gain = sum(gains[b] for b in bands)
                    yield [center, h, seed, label, count, 100 * count / nr,
                           gain / count, 100 * gain / total if total else ""]


def spatial_interaction():
    rows = {(r["lead"], r["direction"], r["name"]): float(r["estimate"])
            for r in table("projection_effects.csv")}
    for h in ("0", "6"):
        values = {}
        for space in ("all", "mean", "contrast"):
            def effect(name):
                return rows[h, space, name]
            interaction = mean(effect(term) for term in ("110-010", "111-011"))
            interaction -= mean(effect(term) for term in ("100-000", "101-001"))
            check(interaction, effect("GQ"))
            values[space] = interaction
        check(values["all"], values["mean"] + values["contrast"])
        yield [h, values["all"], values["mean"], values["contrast"],
               100 * values["contrast"] / values["all"] if values["all"] else ""]


def boundary():
    rows = {(r["level"], r["model"]): r for r in table("subgroups.csv")
            if r["group"] == "position"}
    for level in ("interior", "exterior"):
        g, a = [rows[level, m] for m in ("111", "attention")]
        for h, score in (("0", "now"), ("6", "h6")):
            check(int(g["sites" + h]), int(a["sites" + h]))
            yield [level, h, g["sites" + h], float(g[score]) - float(a[score]),
                   float(g["pooled" + h]) - float(a["pooled" + h])]


def render():
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    def section(header, rows):
        writer.writerow(header.split())
        for row in rows:
            writer.writerow(f"{x:.6f}" if isinstance(x, float) else x for x in row)
    section("center h seed km records records_pct mse_gain_mm2 net_gain_pct", by_distance())
    writer.writerow([])
    section("h GQ_mm2 mean_mm2 contrast_mm2 contrast_pct", spatial_interaction())
    writer.writerow([])
    section("location h sites macro_diff_mm pooled_diff_mm", boundary())
    return out.getvalue()


if __name__ == "__main__":
    print(render(), end="")
