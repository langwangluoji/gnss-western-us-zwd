"""Provisional calendar/space feasibility audit. No external evaluation products."""

from pathlib import Path
import hashlib
import math
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
AIR = HERE / "air"
RAW = HERE.parents[2] / "artifacts/field_memory/air"
YEARS = (2016, 2017, 2018)
ROLES = ("train", "dev", "reserve")
RATIO = np.array([0.6, 0.2, 0.2])
K = 16
WINDOW = 337
LEADS = 6


def require_year(y):
    if y not in YEARS:
        raise ValueError("Development cache only")


def grid(lat, lon):
    return f"{math.floor(lat)}_{math.floor(lon)}"


def assign(frame):
    """One domain at a time. Only code, review group and coordinates enter."""
    keys = ["domain", "site", "review_group", "lat", "lon"]
    sites = frame[keys].drop_duplicates().sort_values("site").reset_index(drop=True)
    if sites.domain.nunique() != 1 or sites.site.duplicated().any():
        raise ValueError("Review domain and moving site identities before assignment")
    sites["grid"] = [grid(r.lat, r.lon) for r in sites.itertuples()]
    parent = {g: g for g in sites.grid}

    def root(g):
        while parent[g] != g:
            g = parent[g]
        return g

    for _, r in sites.groupby("review_group"):
        anchor = min(root(g) for g in r.grid)
        for g in r.grid:
            parent[root(g)] = anchor
    sites["block"] = sites.grid.map(root)
    data = []
    for block, r in sites.groupby("block"):
        band = int(np.searchsorted([36.0, 42.0], r.lat.mean(), side="right"))
        tie = hashlib.sha256(f"air-v1|{block}".encode()).hexdigest()
        data.append((block, r.review_group.nunique(), band, tie))
    # Balance physical groups and counts of indivisible blocks, both over
    # the whole domain and in each latitude stratum. Never optimize on masks.
    counts = np.zeros((4, 2, len(ROLES)))
    target = np.zeros_like(counts)
    for _, n, band, _ in data:
        target[[band, 3]] += np.outer([n, 1], RATIO)
    allocation = {}
    for block, n, band, _ in sorted(data, key=lambda x: (-x[1], x[3])):
        delta = np.array([n, 1])
        scores = []
        for i in range(len(ROLES)):
            trial = counts.copy()
            trial[[band, 3], :, i] += delta
            loss = (trial - target) ** 2 / np.maximum(target, 1)
            scores.append(loss[:3].sum() + 2 * loss[3].sum())
        selected = int(np.argmin(scores))
        counts[[band, 3], :, selected] += delta
        allocation[block] = ROLES[selected]
    sites["role"] = sites.block.map(allocation)
    sites["split_version"] = "draft-v1"
    return sites


def calendar_axes(y):
    require_year(y)
    start = np.datetime64(f"{y}-01-01T00", "h")
    h = np.arange(
        start + np.timedelta64(1, "h"),
        np.datetime64(f"{y + 1}-01-01T00", "h"),
        np.timedelta64(1, "h"),
    )
    issue = np.arange(WINDOW - 1, len(h) - LEADS)
    season = (pd.DatetimeIndex(h[issue]).month.to_numpy() % 12) // 3
    day = (h[issue] - start).astype("timedelta64[D]").astype(int)
    return h, issue, season, day


def eligible(year_frame, target):
    """Choose nearest reference groups independently of current availability."""
    refs = year_frame[
        (year_frame.role == "train") & (year_frame.review_group != target.review_group)
    ]
    if len(refs) < K or refs.review_group.duplicated().any():
        raise ValueError("Insufficient independent reference groups")
    la, lo = np.radians([target.lat, target.lon])
    a, b = np.radians(refs.lat.to_numpy()), np.radians(refs.lon.to_numpy())
    d = np.sin((a - la) / 2) ** 2 + np.cos(a) * np.cos(la) * np.sin((b - lo) / 2) ** 2
    distance = 12742 * np.arcsin(np.sqrt(d.clip(0, 1)))
    idx = np.lexsort((refs.site.to_numpy(), distance))[:K]
    return refs.iloc[idx], distance[idx]


def gap_length(mask):
    edges = np.flatnonzero(np.r_[True, mask, True])
    return int(np.max(np.diff(edges) - 1))


def support(mask, labels, issue):
    """Mask-only diagnostics. No selectors are given labels or future masks."""
    if issue.min() < 336 or issue.max() + LEADS >= len(mask):
        raise ValueError("History or forecast crosses annual boundary")
    # A and B must be available on distinct sites. A complete 2 x 2
    # rectangle also permits matched deletion of its two opposite diagonals.
    counts = mask.sum(axis=1)
    sums = np.r_[0, counts.cumsum()]
    history = sums[issue - 1] - sums[issue - WINDOW + 1]
    a, b = mask[issue - 1], mask[issue]
    both = (a & b).sum(axis=1)
    paired = (history > 0) & (a.sum(axis=1) * b.sum(axis=1) > both)
    current = labels[issue]
    all_leads = np.logical_and.reduce([labels[issue + k] for k in range(LEADS + 1)])
    continuous = np.logical_and.reduce([mask[issue - k] for k in range(2, 8)])
    scattered = np.logical_and.reduce([mask[issue - k] for k in range(2, 123, 24)])
    return dict(
        current=current,
        paired=current & paired,
        fixed_triplet=current & (history > 0) & a[:, 0] & a[:, 1] & b[:, 2],
        paired_through_h6=all_leads & paired,
        rectangle=current & paired & (both >= 2),
        six_drop=current & paired & np.any(continuous & scattered, axis=1),
        natural_gap=current
        & paired
        & ((sums[issue + 1] - sums[issue - WINDOW + 1]) < WINDOW * mask.shape[1]),
    )


def load_masks(domain, y, part):
    require_year(y)
    if domain not in ("temperature", "ozone"):
        raise ValueError("Unknown domain")
    axis, *_ = calendar_axes(y)
    with np.load(RAW / f"{domain}_{y}.npz", allow_pickle=False) as z:
        if not np.array_equal(z["end_utc"], axis):
            raise ValueError("Unexpected time coverage")
        codes = z["site"]
        if not set(codes).issubset(set(part.site)) or len(set(codes)) != len(codes):
            raise ValueError("Archive code missing or repeated")
        # Training roster stays fixed across years. Missing sites are entirely
        # masked, never replaced using information from the development year.
        pool = part[
            part.reference
            | ((part.role == "dev") & (y == 2018) & part.site.isin(codes))
        ]
        pool = (
            pool.sort_values("site")
            .drop_duplicates("review_group")
            .reset_index(drop=True)
        )
        positions = pd.Index(codes).get_indexer(pool.site)
        pool["listed"] = positions >= 0
        mask = np.zeros((len(axis), len(pool)), dtype=bool)
        mask[:, positions >= 0] = np.isfinite(z["value"][:, positions[positions >= 0]])
    return pool, mask


def audit_year(domain, y, part):
    _, issue, season, day = calendar_axes(y)
    pool, valid = load_masks(domain, y, part)
    role = "dev" if y == 2018 else "train"
    targets = pool[(pool.role == role) & pool.listed]
    records = []
    by_block = {}
    fixed_blocks = {}
    refcount = int((pool.role == "train").sum())
    for idx, t in targets.iterrows():
        refs, dist = eligible(pool, t)
        target_mask = valid[:, idx]
        anchor_mask = valid[:, refs.index.to_numpy()]
        s = support(anchor_mask, target_mask, issue)
        coverage = [int(s["paired"][season == j].sum()) for j in range(4)]
        usable = bool(sum(coverage) >= 120 and min(coverage) > 0)
        fixed_counts = [int(s["fixed_triplet"][season == j].sum()) for j in range(4)]
        fixed_ok = bool(sum(fixed_counts) >= 120 and min(fixed_counts) > 0)
        records.append(
            dict(
                domain=domain,
                year=y,
                role=role,
                site=t.site,
                group=t.review_group,
                block=t.block,
                possible=len(issue),
                nearest_km=round(dist[0], 2),
                radius16_km=round(dist[-1], 2),
                longest_gap_hours=gap_length(target_mask),
                reference_coverage=round(anchor_mask.mean().item(), 6),
                **{k: int(x.sum()) for k, x in s.items()},
                **dict(zip(("DJF", "MAM", "JJA", "SON"), coverage)),
                eligible=usable,
                fixed_seasons=sum(v > 0 for v in fixed_counts),
                fixed_eligible=fixed_ok,
                reference_sites="|".join(refs.site),
            )
        )
        if usable:
            by_block.setdefault(t.block, np.zeros(len(issue), dtype=int))
            by_block[t.block] += s["paired"]
        if fixed_ok:
            fixed_blocks.setdefault(t.block, np.zeros(len(issue), dtype=int))
            fixed_blocks[t.block] += s["fixed_triplet"]
    blocks = []
    for days in (7, 14, 28):
        bins = day // days
        for block, v in sorted(by_block.items()):
            strict = np.bincount(
                bins, weights=fixed_blocks.get(block, np.zeros(len(issue)))
            )
            for i, n in enumerate(np.bincount(bins, weights=v)):
                if n > 0:
                    blocks.append(
                        dict(
                            domain=domain,
                            year=y,
                            days=days,
                            space=block,
                            time_id=i,
                            paired=int(n),
                            fixed=int(strict[i]),
                        )
                    )
    ok = [r for r in records if r["eligible"]]
    summary = dict(
        domain=domain,
        year=y,
        role=role,
        reference_pool=refcount,
        reference_listed=int(((pool.role == "train") & pool.listed).sum()),
        target_groups=len(records),
        spatial_blocks=targets.block.nunique(),
        eligible_groups=len(ok),
        eligible_blocks=len(by_block),
        possible=len(issue) * len(records),
        **{
            k: sum(r[k] for r in records)
            for k in (
                "current",
                "paired",
                "fixed_triplet",
                "paired_through_h6",
                "rectangle",
                "six_drop",
                "natural_gap",
            )
        },
        paired_eligible=sum(r["paired"] for r in ok),
        fixed_triplet_eligible=sum(r["fixed_triplet"] for r in ok),
        fixed_screen_groups=sum(r["fixed_eligible"] for r in records),
        fixed_screen_blocks=len(fixed_blocks),
        fixed_screen_hours=sum(
            r["fixed_triplet"] for r in records if r["fixed_eligible"]
        ),
    )
    for days in (7, 14, 28):
        rows = [r for r in blocks if r["days"] == days]
        summary[f"time_blocks_{days}"] = len({r["time_id"] for r in rows})
        summary[f"occupied_cells_{days}"] = len(rows)
        summary[f"fixed_cells_{days}"] = sum(r["fixed"] > 0 for r in rows)
    return records, blocks, summary


def reference_roster(part, frame):
    train_records = frame[frame.year.isin([2016, 2017]) & frame.valid_hours.gt(0)]
    chosen = part[(part.role == "train") & part.site.isin(train_records.site)]
    chosen = chosen.sort_values("site").drop_duplicates("review_group")
    return part.assign(reference=part.site.isin(chosen.site))


def main():
    raw = pd.read_csv(AIR / "coverage.csv", dtype={"site": str, "review_group": str})
    if set(raw.year) != set(YEARS):
        raise ValueError("Only pre-confirmation metadata accepted")
    sites, details, cells, stats = [], [], [], []
    for domain, frame in raw.groupby("domain"):
        part = reference_roster(assign(frame), frame)
        sites.append(part)
        for year in YEARS:
            rows, blocks, summary = audit_year(domain, year, part)
            details.extend(rows)
            cells.extend(blocks)
            stats.append(summary)
    for suffix, df in [
        ("", pd.concat(sites)),
        ("_support", pd.DataFrame(details)),
        ("_blocks", pd.DataFrame(cells)),
        ("_summary", pd.DataFrame(stats)),
    ]:
        df.to_csv(AIR / f"splits{suffix}.csv", index=False, lineterminator="\n")
    print(pd.DataFrame(stats).to_string(index=False))


if __name__ == "__main__":
    main()
