"""Offline tests using the tracked CSVs and manifests, with no raw data access."""

from pathlib import Path
import json, hashlib
import pandas as pd
import numpy as np

P = Path(__file__).resolve().parent
Q = P.parent / "calendar_changes" / "evidence"


def read(p):
    return pd.read_csv(p, dtype={"station": str}, float_precision="round_trip")


def load(q):
    return json.loads(q.read_bytes())


def test_checks():
    for sheet in [P / "inventory.json", Q / "scores.json"]:
        table = load(sheet)["tables"]
        for k, v in table.items():
            assert (
                hashlib.sha256(
                    (sheet.parent / k).with_suffix(".csv").read_bytes()
                ).hexdigest()
                == v
            )
    r = load(P / "inventory.json")
    for key, value in r["sources"].items():
        assert hashlib.sha256((P.parents[3] / key).read_bytes()).hexdigest() == value
    d = load(Q / "ledger.json")
    assert len(d["verification"]) == 11
    assert sum(z["valid_curves"] for z in d["verification"]) == 608
    assert sum(z["checks"]["annual"] for z in d["verification"]) == 2376
    assert sum(z["checks"]["pairs"] for z in d["verification"]) == 12672
    for m in d["verification"]:
        assert max(m["checks"]["diff_levels"].values()) < 1e-6
        assert max(m["checks"]["diff_changes"].values()) < 1e-6


def test_station_counts():
    s = read(P / "stations.csv")
    a = read(P / "attribution.csv")
    b = read(P / "credits.csv")
    r = read(P / "retrieval.csv")
    ledger = load(P / "inventory.json")
    assert len(s) == s.station.nunique() == ledger["planned_sites"]
    assert s.station.str.fullmatch(r"[A-Z0-9]{4}").all()
    assert not s[(s.page_status != 200) & (s.downloaded_years > 0)].shape[0]
    assert s.downloaded_years.gt(0).sum() == ledger["sites_with_product"]
    assert s.downloaded_years.sum() == ledger["distinct_station_years"]
    assert s.versions.sum() == ledger["distinct_files"]
    assert sum(r.files) == ledger["requests"]
    assert sum(r.loc[r.status == 200, "files"]) == ledger["successes"]
    assert set(a.doi) == set(b.doi)
    assert a.doi.str.lower().nunique() == ledger["distinct_dois"]
    assert a.downloaded.notna().sum() == ledger["dois_with_product"]
    assert b[["creators", "title", "publisher", "year"]].notna().all().all()
    for row in b.itertuples():
        listed = s[
            s.station_doi.fillna("")
            .str.split(" | ", regex=False)
            .map(lambda k: row.doi in k)
        ]
        assert set(listed.station) == set(row.listed.split(" | "))
        assert set(listed[listed.downloaded_years > 0].station) == (
            set(row.sites.split(" | ")) if pd.notna(row.sites) else set()
        )
        if row.doi.startswith("10.7283/"):
            assert row.listed.lower() in row.title.lower()


def test_annual_differences():
    t = read(Q / "differences_years.csv")
    q = read(Q / "differences.csv")
    labels = ["panel", "model", "endpoint", "support", "lag"]
    z = t[t.sites.gt(0)]
    fields = [
        "target_sq",
        "season_sq",
        "model_sq",
        "change_sq",
        "interaction",
        "own",
        "cross",
        "rebase_sq",
        "replace_sq",
    ]
    assert len(z) > 0 and not t.duplicated(labels + ["a", "b"]).any()
    np.testing.assert_allclose(
        z.target_sq - z.model_sq,
        z.season_term + z.own + z.cross + z.interaction,
        atol=1e-6,
    )
    for selection, x in [("all", z), ("adjacent", z[z.b == z.a + 1])]:
        d = q[q.selection == selection].set_index(labels).sort_index()
        s = x.groupby(labels)[fields].mean().sort_index()
        np.testing.assert_allclose(d.loc[s.index, fields].values, s, atol=2e-8)
        for k in ["season", "model", "change", "rebase", "replace"]:
            values = 1 - s[k + "_sq"] / s.target_sq
            np.testing.assert_allclose(
                d.loc[s.index, k + "_skill"].values, values, atol=1e-9
            )
    # Independently drop all observations involving one year and recompute
    # the range of the change-only skill. Never treat 36 pairs as independent.
    parts = []
    for y in range(2017, 2026):
        sub = (
            z[(z.a != y) & (z.b != y)].groupby(labels)[["target_sq", "change_sq"]].sum()
        )
        parts.append(1 - sub.change_sq / sub.target_sq)
    stack = pd.concat(parts, axis=1)
    d = q[q.selection == "all"].set_index(labels)
    np.testing.assert_allclose(
        d.loc[stack.index, "change_skill_min"], stack.min(1), atol=1e-9
    )
    np.testing.assert_allclose(
        d.loc[stack.index, "change_skill_max"], stack.max(1), atol=1e-9
    )


def test_absolute():
    a = read(Q / "levels_years.csv")
    p = read(Q / "levels.csv")
    for selection, t in [("all", a), ("after_2017", a[a.year > 2017])]:
        ref = p[p.selection == selection]
        keys = ["panel", "support", "endpoint", "model"]
        u = t.groupby(keys)[["rmse", "mse", "bias", "mae"]].mean()
        np.testing.assert_allclose(
            ref.set_index(keys).loc[u.index, u.columns],
            u,
            rtol=1e-8,
            atol=1e-8,
            equal_nan=True,
        )
        grid = u.rmse.unstack("model")
        rows = ref.set_index(keys)
        for k in ["season", "fixed", "short", "week_west"]:
            g = grid.rsub(grid[k], axis=0)
            np.testing.assert_allclose(
                rows["gain_" + k].unstack("model").loc[g.index, g.columns],
                g,
                atol=1e-8,
                rtol=1e-8,
                equal_nan=True,
            )
    x = a.loc[a.year == 2017].pivot(
        index=["panel", "endpoint", "support"], columns="model", values="rmse"
    )
    for k in ["short", "week_west"]:
        for suffix in ["_replace", "_rebase"]:
            np.testing.assert_array_equal(x[k], x[k + suffix])
    np.testing.assert_array_equal(x.fixed, x.season)
