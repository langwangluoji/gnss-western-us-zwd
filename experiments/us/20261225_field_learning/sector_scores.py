"""Fixed-pool and measurement-sector transfer at common western locations."""

from itertools import product

import numpy as np
import pandas as pd

from sector_transfer import (
    HOME,
    REG,
    ISSUE,
    MODES,
    BANDS,
    LAYOUTS,
    FITS,
    SEEDS,
    BASE,
    select,
    check,
)
from catalog import COHORTS, areas
from domain import HERE, WORK, digest, read, inputs, frame, table
from resampling import Blocks, Macro, stats, ENDPOINTS, DRAWS
from thinning import open_plan

RULES = ("absolute", "relative")
CODES = ("00", "10", "01", "11")
UNIVERSAL = (
    "111",
    "101",
    "full_relative",
    "mixed_absolute",
    "mixed_relative",
    "attention",
)
FAMILY = tuple(
    [
        f"paired:{rule}:{effect}"
        for rule in RULES
        for effect in ("training", "observation", "interaction")
    ]
    + [f"natural:{rule}:both-residual" for rule in RULES]
)


def evidence(inventory=False):
    if inventory and not ISSUE.is_file():
        return dict(
            pending=[ISSUE.name],
            issued=sum(len(list((HOME / layout).glob("*.json"))) for layout in LAYOUTS),
        )
    from seal import weight_path

    data = inputs()
    dates, states = select(data, frame()[0])
    src = check()
    assert src["seasons"]["last"] == 429527
    listing = pd.read_csv(ISSUE, dtype={"tag": str})
    expected = set(product(LAYOUTS, FITS, SEEDS))
    assert len(expected) == len(listing) == 80
    assert set(zip(listing.layout, listing.tag, listing.seed)) == expected
    max_diff = 0
    for layout, s in states.items():
        with np.load(HOME / layout / "geometry.npz") as bank:
            np.testing.assert_array_equal(bank["ix"], dates)
            np.testing.assert_array_equal(bank["keep"], s["keep"])
            valid = np.isfinite(s["z"][s["ts"] - s["start"]])
            np.testing.assert_array_equal(bank["count"], valid.sum(1))
            assert all(np.isfinite(bank[k]).all() for k in bank)
            for side, is_north in zip(BANDS, (True, False)):
                take = (frame()[1].lat.to_numpy() >= 37.75) == is_north
                if not layout.endswith(side):
                    assert bank["interior"][:, take].max() == 0
                    assert bank["km"][:, take].min() > 100
    for row in listing.itertuples():
        file = HOME / row.layout / f"{row.tag}_{row.seed}.npz"
        saved = read(file.with_suffix(".json"))
        assert all(saved[k] == getattr(row, k) for k in saved if k != "restriction")
        assert saved["values"] == digest(file) and saved["weights"] == digest(
            weight_path(row.tag, row.seed)
        )
        assert saved["core"] == digest(WORK / "core/wet_field.py") and saved[
            "sources"
        ] == digest(REG)
        assert saved["code"] == digest(HERE / "sector_issue.py") and saved[
            "predict"
        ] == digest(HERE / "predict.py")
        assert row.backend == "cpu" and row.batch == 4
        assert (
            abs(saved["restriction"] - row.restriction) < 1e-12
            and row.restriction <= 0.001
        )
        max_diff = max(max_diff, saved["restriction"])
        with np.load(file) as pkt:
            assert pkt["p"].shape == (669, 150, 7) and np.isfinite(pkt["p"]).all()
    return dict(
        issued=digest(ISSUE), design=digest(REG), files=len(expected), max_diff=max_diff
    )


def tag_for(key, side):
    """Map a relative training and source label at this query to absolute sectors."""
    name, bits = key.split(":")
    if side not in BANDS or bits not in CODES:
        raise ValueError(key)
    src = BANDS[BANDS.index(side) ^ int(bits[1])]
    train = BANDS[BANDS.index(side) ^ int(bits[0])]
    if name in RULES:
        tag = f"{train}_{name}"
    elif name in ("harmonic", "residual"):
        tag = f"{name}_{train}"
    elif name in (*UNIVERSAL, *BASE, "km") and bits[0] == "0":
        tag = name
    else:
        raise ValueError(key)
    return src, tag


def designs():
    for name, bits in product((*RULES, "residual"), CODES):
        yield f"{name}:{bits}"
    for bits in ("00", "10"):
        yield "harmonic:" + bits
    for name, bits in product((*UNIVERSAL, *BASE), ("00", "01")):
        yield f"{name}:{bits}"


def stitch(key, north, get):
    """Getters return arrays in time, station, optional lead order."""
    a, b = (get(*tag_for(key, side)) for side in BANDS)
    if a.shape != b.shape or len(north) != a.shape[1]:
        raise ValueError("Mismatched sector allocations")
    cond = north.reshape(1, -1, *([1] * (a.ndim - 2)))
    return np.where(cond, a, b)


def related(d):
    out = {}
    for mode, bank in d.items():
        for rule in RULES:
            a, b, c, e = [bank[f"{rule}:{j}"] for j in CODES]
            out.update(
                {
                    f"{mode}:{rule}:{k}": v
                    for k, v in dict(
                        training=b - a,
                        observation=c - a,
                        joint=e - a,
                        interaction=e - b - c + a,
                        training_remote=e - c,
                        observation_remote=e - b,
                    ).items()
                }
            )
            for base, k in [
                ("residual", "11"),
                ("harmonic", "10"),
                ("kriging", "01"),
                ("idw", "01"),
                ("111", "01"),
                ("attention", "01"),
            ]:
                out[f"{mode}:{rule}:both-{base}"] = e - bank[f"{base}:{k}"]
            out[f"{mode}:{rule}:local-residual"] = a - bank["residual:00"]
            np.testing.assert_allclose(
                e - a, (b - a) + (c - a) + (e - b - c + a), atol=1e-10
            )
        for code in CODES:
            out[f"{mode}:relative-absolute:{code}"] = (
                bank["relative:" + code] - bank["absolute:" + code]
            )
        out[f"{mode}:residual-harmonic:11"] = bank["residual:11"] - bank["harmonic:10"]
        for bits in ("00", "01"):
            for comp in ("101", "kriging", "attention", "full_relative"):
                out[f"{mode}:111-{comp}:{bits}"] = (
                    bank["111:" + bits] - bank[comp + ":" + bits]
                )
    assert set(FAMILY) <= out.keys()
    return out


def contrasts(bank):
    change = related(bank)
    dfs = []
    for j, reg in enumerate(COHORTS):
        for k in (0, 1, 6, 7):
            a = {key: value[:, j, k] for key, value in change.items()}
            dfs.append(
                stats(a, FAMILY if not k and not j else None).assign(
                    region=reg, endpoint=ENDPOINTS[k]
                )
            )
    return pd.concat(dfs, ignore_index=True)


def predictor(mode, seed):
    """Use only already issued arrays. At most one member held in memory."""
    files = {}
    for side in BANDS:
        path = HOME / f"{mode}_{side}"
        with np.load(path / "geometry.npz") as f:
            for tag in BASE:
                a = f[tag]
                files[side, tag] = np.broadcast_to(a[..., None], a.shape + (7,))
            files[side, "km"] = f["km"]
            for which in BANDS:
                for name in ("residual", "harmonic"):
                    tag = f"{name}_{which}"
                    files[side, tag] = f[f"{tag}_{seed}"]
        for tag in FITS:
            with np.load(path / f"{tag}_{seed}.npz") as src:
                files[side, tag] = src["p"]
    return lambda source, tag: files[source, tag]


def breakdown(error, dist, lat):
    for region, area in zip(COHORTS, areas(lat)):
        for lower, upper in ((0, 300), (300, 600), (600, np.inf)):
            use = (dist > lower) & (dist <= upper) & np.isfinite(error) & area[None]
            val = error[use]
            if len(val):
                yield dict(
                    region=region,
                    lower_km=lower,
                    stations=int(use.any(0).sum()),
                    pairs=len(val),
                    km=dist[use].mean(),
                    rmse=np.sqrt(np.mean(val**2)),
                    mae=np.mean(abs(val)),
                    bias=val.mean(),
                )


def evaluate(macro, y, lat, loader=predictor):
    north = lat >= 37.75
    regions = areas(lat)
    bank = {}
    raw = []
    distance = []
    levels = []
    for mode in MODES:
        members = {tag: [] for tag in designs()}
        for seed in SEEDS:
            readout = loader(mode, seed)
            d = stitch("km:01", north, readout)
            for tag in designs():
                if tag.split(":")[0] in BASE and seed != SEEDS[0]:
                    continue
                p = stitch(tag, north, readout).astype(float)
                error = p - y
                value = macro.evaluate(error, regions)[:, 0]
                members[tag].append(value)
                idx = 0 if tag.split(":")[0] in BASE else seed
                for j, reg in enumerate(COHORTS):
                    raw.append(
                        dict(
                            mode=mode,
                            model=tag,
                            seed=idx,
                            region=reg,
                            **dict(zip(ENDPOINTS, value[0, j])),
                        )
                    )
                if mode == "natural" and (tag.endswith("1") or tag == "harmonic:10"):
                    e = np.where(macro.eligible[None, :, 0], error[:, :, 0], np.nan)
                    for row in breakdown(e, d, lat):
                        distance.append(dict(model=tag, seed=idx, **row))
            del readout
        bank[mode] = {k: np.mean(a, axis=0) for k, a in members.items()}
        for k, x in bank[mode].items():
            for j, reg in enumerate(COHORTS):
                levels.append(
                    dict(
                        mode=mode, model=k, region=reg, **dict(zip(ENDPOINTS, x[0, j]))
                    )
                )
    ci = contrasts(bank)
    return dict(
        means=pd.DataFrame(levels),
        fits=pd.DataFrame(raw),
        ci=ci,
        distance=pd.DataFrame(distance),
    )


def score(data, y, lat, draws=DRAWS):
    ref, q = frame()
    np.testing.assert_array_equal(lat, q.lat.to_numpy())
    ix, _ = select(data, ref)
    B = Blocks(data["ts"][ix], data["q"], draws=draws, anchor=data["ts"][0])
    ys = y[ix].astype(float)
    macro = Macro(B, np.isfinite(ys), 30, np.isfinite(y).sum(0) >= 120)
    return evaluate(macro, ys, lat)


def run(data, y, lat, folder, seal):
    assert evidence() == seal["fixed"]["sector_transfer"]
    out = score(data, y, lat)
    needed = pd.read_csv(folder / "thinning_counts.csv")
    loc = out["means"]
    assert len(loc) == 180 and len(out["fits"]) == 336
    assert out["ci"].sim_hi.notna().sum() == 8
    ix, _ = select(data, frame()[0])
    observed = np.isfinite(y[ix])
    mask = (observed.sum(0) >= 30) & (np.isfinite(y).sum(0) >= 120)
    np.testing.assert_array_equal(needed.stations, mask.sum(0))
    np.testing.assert_array_equal(needed.pairs, (observed & mask[None]).sum((0, 1)))
    for key, df in out.items():
        table(folder / f"sector_transfer_{key}.csv", df)


if __name__ == "__main__":
    open_plan()
    print(evidence())
