"""Two-sided transfer under independently varied inference densities in 2019.

Descriptive replay of the existing sector fits, no new fit or site evaluation.
The deployment and the mixed training pool are matched across parameterizations.
"""

import numpy as np
import pandas as pd

from dev_statistics import dev_data, get, GF, SEEDS
from catalog import areas, COHORTS, RULES, WORK
from domain import HERE, table, dump, read, digest
from resampling import Blocks, Macro, DRAWS, stats, ENDPOINTS, endpoints, ratio

DENSITIES = {10: 91, 20: 182, 40: 363}
TAGS = ("mixed", "north", "south")
PAIRS = ("same", "opposite", "mixed", "full")


def verify_pools(seed, metadata):
    groups = {}
    for name in TAGS:
        file = WORK / "geography" / f"pool_{name}_{seed}.json"
        rec = read(file)
        stations = metadata.set_index("station").loc[rec["stations"]]
        assert len(stations) == stations.physical_group.nunique() == 360
        assert stations.role.eq("train").all()
        assert rec["first_hour"] >= 403224 + 167 and rec["last_label"] < 429528
        groups[name] = set(stations.physical_group)
        limits = metadata[
            metadata.physical_group.isin(groups[name]) & metadata.role.eq("train")
        ]
        if name == "north":
            assert limits.lat.min() >= 38.25
        elif name == "south":
            assert limits.lat.max() <= 37.25
    assert not groups["north"] & groups["south"]


def contrasts(b):
    out = {}
    for name in PAIRS:
        out["relative-" + name] = b[name + "_relative"] - b[name + "_absolute"]
    for mode in RULES:
        out["gap-" + mode] = b["opposite_" + mode] - b["same_" + mode]
        out["local-" + mode] = b["same_" + mode] - b["mixed_" + mode]
        out["diversity-" + mode] = b["mixed_" + mode] - b["full_" + mode]
    out["interaction"] = out["gap-relative"] - out["gap-absolute"]
    np.testing.assert_allclose(
        out["interaction"], out["relative-opposite"] - out["relative-same"], atol=1e-11
    )
    return out


def paired(errors, north, same):
    use = north if same else ~north
    return np.where(use[None, None, :, None], errors["north"], errors["south"])


def direct(e, mask):
    v = e[:, :, mask, :].astype(float)
    rmse = np.sqrt(ratio(np.nansum(v * v, axis=1), np.isfinite(v).sum(1)))
    return endpoints(np.nanmean(rmse, axis=1))


def run():
    ts, q, y, labels = dev_data()
    density = np.array([int(round(float(k.split("_")[-1]) * 100)) for k in labels])
    meta = pd.read_csv(GF / "data_v1/split.csv", dtype={"station": str})
    lat = meta[meta.role == "dev"].lat.to_numpy()
    regions = areas(lat)
    blocks = Blocks(ts, q, draws=DRAWS)
    obs = np.isfinite(y)
    score = Macro(blocks, obs, 1)
    store = {d: {} for d in DENSITIES}
    configs = {}
    checks = []
    for s in SEEDS:
        verify_pools(s, meta)
        for mode in RULES:
            errors = {}
            for tag in (*TAGS, "full"):
                fit = "111" if (tag, mode) == ("full", "absolute") else f"{tag}_{mode}"
                e, sha = get(fit, s, ts, labels)
                assert np.array_equal(np.isfinite(e), np.broadcast_to(obs, e.shape))
                errors[tag] = e
                configs[f"{fit}_{s}"] = sha
            for tag in PAIRS:
                key = f"{tag}_{mode}"
                e = (
                    paired(errors, regions[2], tag == "same")
                    if tag in ("same", "opposite")
                    else errors[tag]
                )
                expected = np.stack([direct(e, part) for part in regions], 1)
                for i, (d, layout) in enumerate(zip(density, labels)):
                    # Draws resample the same site squares and issue blocks in all nine layouts.
                    value = score.evaluate(e[i], regions)[:, 0]
                    np.testing.assert_allclose(value[0], expected[i], rtol=0, atol=1e-9)
                    store[d][key] = store[d].get(key, 0.0) + value / 6
                    for region, row in zip(COHORTS, expected[i]):
                        checks.append(
                            dict(
                                seed=s,
                                rule=key,
                                layout=layout,
                                references=DENSITIES[d],
                                sector=region,
                                **dict(zip(ENDPOINTS, row)),
                            )
                        )
                print("sector", s, key, flush=True)
    main = []
    changes = {}
    for d, b in store.items():
        assert (density == d).sum() == 3
        for key, arr in b.items():
            for name, row in zip(COHORTS, arr[0]):
                main.append(
                    dict(
                        rule=key,
                        references=DENSITIES[d],
                        sector=name,
                        **dict(zip(ENDPOINTS, row)),
                    )
                )
        changes[str(DENSITIES[d])] = contrasts(b)
    changes["363-91"] = {k: changes["363"][k] - changes["91"][k] for k in changes["91"]}
    tables = []
    for label, delta in changes.items():
        for i, loc in enumerate(COHORTS):
            for k in (0, 6, 7):
                out = stats({key: v[:, i, k] for key, v in delta.items()})
                tables.append(
                    out.assign(sector=loc, references=label, lead=ENDPOINTS[k])
                )
    table(HERE / "sector_development.csv", pd.DataFrame(main))
    table(HERE / "sector_development_details.csv", pd.DataFrame(checks))
    table(HERE / "sector_development_changes.csv", pd.concat(tables, ignore_index=True))
    dump(
        HERE / "sector_development.json",
        dict(
            seed=SEEDS,
            split=2019,
            observations={
                name: (obs[:, part].sum(0) >= 1).sum(0).tolist()
                for name, part in zip(COHORTS, regions)
            },
            reference_counts=list(DENSITIES.values()),
            site_eligibility=1,
            data=configs,
            code=digest(HERE / "sector_development.py"),
            blocks=blocks.records(),
        ),
    )


if __name__ == "__main__":
    run()
