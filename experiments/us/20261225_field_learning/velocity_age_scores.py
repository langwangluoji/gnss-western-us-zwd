"""Fixed-weight displacement substitutions, matched on issue and station."""

import numpy as np
import pandas as pd

from domain import HERE, digest, dump, table
from resampling import Blocks, Macro, DRAWS, ENDPOINTS, stats
from velocity_age import (
    SEEDS,
    SCENARIOS,
    FAMILY,
    INDEX,
    path,
    archive,
    evidence,
    contrasts,
)

SAMPLING = ("crossed", "time")
BALLOON_FAMILY = ("alignment", "total")


def packets(panel):
    for seed in SEEDS:
        with np.load(path(panel, seed)) as stored:
            yield seed, dict(stored)


def spatial(ts, q, y, data, minimum=120, draws=DRAWS):
    """Predictions are in mm. Preserve the main mask on the original issues."""
    y = y.astype(float)
    blocks = Blocks(ts, q, draws=draws)
    val = Macro(blocks, np.isfinite(y), minimum)
    summary = []
    individual = []
    for seed, p in data:
        np.testing.assert_array_equal(p["ts"], ts)
        scores = {}
        for tag in SCENARIOS:
            diff = p[tag].astype(float) - y
            assert diff.shape == y.shape
            scores[tag] = val.evaluate(diff)[:, :, 0]
        tab = contrasts(scores)
        for tag, value in tab.items():
            np.testing.assert_allclose(value[0, 0], value[0, 1], atol=1e-9)
            individual.append(
                dict(seed=seed, name=tag, **dict(zip(ENDPOINTS, value[0, 0])))
            )
        summary.append(tab)
    total = {k: np.mean([row[k] for row in summary], axis=0) for k in summary[0]}
    rows = []
    for i, mode in enumerate(SAMPLING):
        for j, name in enumerate(ENDPOINTS):
            family = FAMILY if name == "h6" and i == 0 else None
            d = stats({k: v[:, i, j] for k, v in total.items()}, simultaneous=family)
            rows.append(d.assign(endpoint=name, sampling=mode))
    return pd.concat(rows, ignore_index=True), pd.DataFrame(individual)


def run(sample, y, folder, seal):
    assert seal["fixed"]["velocity_age"] == evidence()
    ts = sample["ts"]
    scores, separate = spatial(ts, sample["q"], y, packets("spatial"))
    # Mean absolute replay error and endpoint discrepancy are bounded by
    # a common maximum over the original CPU and GPU prediction archives.
    ref = pd.read_csv(folder / "mean_seed.csv", dtype={"model": str})
    ref = ref[(ref.model == "continued") & (ref.region == "all")].set_index("seed")
    measured = separate[separate.name == "F"].set_index("seed")
    delta = []
    for seed in SEEDS:
        with (
            np.load(archive("spatial", seed)) as old,
            np.load(path("spatial", seed)) as new,
        ):
            np.testing.assert_array_equal(new["names"], sample["names"])
            err = np.abs(old["p"].astype(float) - new["F"])
            assert err.shape == y.shape
            bound = np.max(err, axis=(0, 1))
            diff = abs(
                measured.loc[seed, ENDPOINTS].to_numpy(float)
                - ref.loc[seed, ENDPOINTS].to_numpy(float)
            )
            assert (
                np.all(diff[:7] <= bound + 1e-7) and diff[-1] <= bound[1:].mean() + 1e-7
            )
            delta.append(
                dict(
                    seed=seed,
                    maximum=err.max(),
                    macro_gap=diff.tolist(),
                    mean=err.mean(),
                )
            )
    table(folder / "velocity_age_scores.csv", scores)
    table(folder / "velocity_age_members.csv", separate)
    dump(
        folder / "velocity_age_replay.json",
        dict(replay=delta, draws=DRAWS, index=digest(INDEX)),
    )


def balloon_member(d, obs, p, bootstrap):
    from wind_scores import group_ids, centred, changes, agreement, select_times

    k = select_times(p["ts"], d.hour.to_numpy() - 6)
    i = pd.Index(p["names"]).get_indexer(d.station)
    assert i.min() >= 0 and len(set(zip(k, i))) == len(d)
    loc = k, i
    ids = np.arange(len(d))
    truth = d.integral.to_numpy()
    out = {}
    for key in SCENARIOS:
        macro, _, _ = bootstrap.rmse(ids, p[key][loc][:, 6].astype(float) - truth)
        out[key] = macro
    results = contrasts(out)
    use, g = group_ids(d, d.share.to_numpy() >= 0.90)
    previous, nextrow = changes(d, use)
    left, right = use[previous], use[nextrow]
    wind = obs[use]
    anomaly = centred(wind, g)
    diff = wind[nextrow] - wind[previous]
    assert (np.isfinite(anomaly)).all()
    v = {}
    for key in ("C", "D"):
        row = p[key][loc][:, 1, :].astype(float)[use]
        v[key] = row
        for name, raw, target, idx in [
            ("raw", row, wind, use),
            ("centred", centred(row, g), anomaly, use),
            ("changes", row[nextrow] - row[previous], diff, right),
        ]:
            score, _ = agreement(raw, target, idx, bootstrap)
            for item in ("D", "graph_rms", "wind_rms", "vector_rmse"):
                results[f"{key}_{name}_{item}"] = score[item]
    results["alignment"] = results["C_centred_D"] - results["D_centred_D"]
    results["raw_alignment"] = results["C_raw_D"] - results["D_raw_D"]
    results["change_alignment"] = results["C_changes_D"] - results["D_changes_D"]
    diagnostic, _ = agreement((v["C"] - v["D"])[nextrow], diff, right, bootstrap)
    results["day_update"] = diagnostic["D"]
    hours = d.hour.to_numpy()[right] - d.hour.to_numpy()[left]
    support = dict(
        full=len(d),
        wind=len(use),
        sites=int(d.station.iloc[use].nunique()),
        changes=len(right),
        hour_gap={str(t): int((hours == t).sum()) for t in np.unique(hours)},
    )
    return results, support


def balloon():
    from wind_scores import Resample, get_measurements

    info = dict(
        issued=evidence(),
        code=digest(HERE / "velocity_age_scores.py"),
        wind_code=digest(HERE / "wind_scores.py"),
        wind_file=digest(HERE / "wind_results.csv"),
    )
    d, w = get_measurements("2022-25")
    boot = Resample(d, 2022)
    metrics = []
    fits = []
    ref = pd.read_csv(HERE / "wind_members.csv")
    for seed, packet in packets("balloon"):
        results, metadata = balloon_member(d, w["column"], packet, boot)
        print(seed, metadata, flush=True)
        assert (
            metadata["full"] == 39438
            and metadata["wind"] == 36180
            and metadata["sites"] == 15
        )
        assert (
            metadata["changes"] == 33702 and info.get("support", metadata) == metadata
        )
        info["support"] = metadata
        key = (
            (ref.seed == seed)
            & (ref.layout == "ngl")
            & (ref.metric == "igra_full_macro_motion")
        )
        np.testing.assert_allclose(
            results["F"][0, 0], ref.loc[key, "estimate"].item(), atol=0.0001, rtol=0
        )
        for name, v in results.items():
            np.testing.assert_allclose(v[0, 0], v[1, 0], atol=1e-9)
            fits.append(dict(seed=seed, name=name, value=v[0, 0]))
        metrics.append(results)
    frames = []
    for i, mode in enumerate(SAMPLING):
        a = {k: np.mean([x[k][i] for x in metrics], axis=0) for k in metrics[0]}
        tab = stats(a, simultaneous=BALLOON_FAMILY).assign(sampling=mode)
        print(
            tab[tab.name.isin((*FAMILY, "alignment", "day_update"))].to_string(
                index=False
            )
        )
        frames.append(tab)
    table(HERE / "velocity_age_balloon.csv", pd.concat(frames, ignore_index=True))
    table(HERE / "velocity_age_balloon_members.csv", pd.DataFrame(fits))
    dump(HERE / "velocity_age_balloon.json", info)


if __name__ == "__main__":
    balloon()
