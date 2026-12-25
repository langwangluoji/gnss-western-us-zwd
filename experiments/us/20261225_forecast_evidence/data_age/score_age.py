"""Summaries with matched sites, equal geographical weights and common date blocks."""

from age_replay import *
from intervals import combine, intervals, signflip

SEED = 2026122505
GROUPS = {
    "nine_regions": COHORTS,
    "pacific": [(g, r) for g, r in COHORTS if g == "pacific"],
}
INDEX = ["model", "endpoint", "support", "delay"]


def regional(t, cells, keys, fields):
    tag = pd.DataFrame(cells, columns=["study", "region"])
    q = t.merge(tag, on=["study", "region"], validate="many_to_one")
    g = q.groupby(keys)
    assert (
        g.size().eq(len(tag)).all()
        and not q.duplicated(keys + ["study", "region"]).any()
    )
    count = g[["sites", "records"]].sum()
    out = (
        q.groupby(keys + ["region"])[fields]
        .mean()
        .groupby(keys)[fields]
        .mean()
        .join(count)
    )
    ok = g.sites.min() > 0
    out.loc[~ok, fields] = np.nan
    out.loc[~ok, ["sites", "records"]] = 0
    return out.reset_index()


def statistics(frame, fields, paired):
    bb = frame.groupby(INDEX)
    out = bb[fields].mean()
    out["planned"] = bb.size()
    out["available"] = bb.rmse.count()
    out["records"] = bb.records.sum()
    out["station_cells"] = bb.sites.sum()
    u = out.rmse.unstack("delay")
    for ref in ([0, 12] if 12 in u.columns else ["fresh", "season"]):
        key = "gain_over_" + str(ref)
        out[key] = u[ref].reindex(out.index.droplevel("delay")).values - out.rmse
    if paired:
        out["skill"] = 1 - out.mse / out.target_sq
    return out.reset_index()


def aggregate(name):
    t = read(name)
    paired = name == "contrasts"
    fields = ["rmse", "mse", "bias", "mae"] + (["target_sq"] if paired else [])
    time = ["a", "b"] if paired else ["year"]
    keys = INDEX + time
    years = []
    groups = []
    location = []
    for panel, cells in GROUPS.items():
        sub = regional(t, cells, keys, fields)
        years.append(sub.assign(panel=panel))
        stats = statistics(sub, fields, paired)
        seen = np.unique(sub[time].values)
        leave = []
        for y in seen:
            z = sub[~sub[time].eq(y).any(axis=1)]
            leave.append(statistics(z, fields, paired))
        names = (
            ["rmse", "gain_over_12", "skill"]
            if paired
            else (
                ["rmse", "gain_over_12"]
                if name == "annual"
                else ["rmse", "gain_over_season", "gain_over_fresh"]
            )
        )
        drop = pd.concat(leave).groupby(INDEX)[names].agg(["min", "max"])
        drop.columns = ["_".join(q) for q in drop.columns]
        stats = stats.merge(drop.reset_index(), on=INDEX, validate="one_to_one")
        groups.append(stats.assign(panel=panel))
        for r in dict.fromkeys(r for _, r in cells):
            geo = regional(t, [(g, z) for g, z in cells if z == r], keys, fields)
            location.append(
                statistics(geo, fields, paired).assign(panel=panel, region=r)
            )
    return [pd.concat(v, ignore_index=True) for v in [groups, location, years]]


def perturb(yearly):
    out = []
    means = []
    contrasts = [(12, i) for i in range(7)] + [(i, 0) for i in range(1, 7)]
    for panel, cells in GROUPS.items():
        regional = []
        for r in dict.fromkeys(r for _, r in cells):
            paths = [CACHE / (k + "_" + z) / "draws.npy" for k, z in cells if z == r]
            regional.append(np.mean([np.load(f) for f in paths], axis=0))
        draws = np.mean(regional, axis=0)
        y = yearly[(yearly.support == "standard") & (yearly.panel == panel)]
        for j, rule in enumerate(RULES):
            orig = y[y.model == rule].set_index(["year", "endpoint", "delay"])
            cols = [(a, b, e) for a, b in contrasts for e in LEADS]
            tp = []
            rep = []
            for a, b, e in cols:
                base = orig.xs((e, a), level=["endpoint", "delay"]).sort_index()
                cand = orig.xs((e, b), level=["endpoint", "delay"]).sort_index()
                assert list(base.index) == list(YEARS) == list(cand.index)
                assert (base.sites == cand.sites).all() and (
                    base.records == cand.records
                ).all()
                p = (base.rmse - cand.rmse).to_numpy()
                tp.append(p)
                slot = tuple(LEADS).index(e)
                x = draws[:, :, j, slot]
                rep.append(x[:, :, AGES.index(a)] - x[:, :, AGES.index(b)])
            obs = np.stack(tp, -1)
            samples = np.stack(rep, -1)
            assert samples.shape == (9, REPS, 52)
            d = combine(obs, samples, seed=SEED)
            info = pd.DataFrame(
                cols, columns=["reference_age", "forecast_age", "endpoint"]
            )
            flip, maximum = signflip(obs)
            for mode, m in d.items():
                v = intervals(obs, m)
                report = info.assign(
                    **v,
                    model=rule,
                    mode=mode,
                    flip=flip,
                    flip_max=maximum,
                    panel=panel,
                    replicates=REPS,
                )
                out.append(report)
            for idx, yr in enumerate(YEARS):
                means.append(
                    info.assign(model=rule, panel=panel, year=yr, gain=obs[idx])
                )
    return pd.concat(out), pd.concat(means)


def run():
    inputs, records = available()
    tracking = load(DEST / "ledger.json")
    assert tracking["sources"] == inputs and tracking["records"] == records
    for k, v in tracking["tables"].items():
        assert digest(DEST / k) == v
    reports = {}
    for name in ["annual", "contrasts", "earlier"]:
        a, b, y = aggregate(name)
        reports[name + "_mean"] = a
        reports[name + "_regions"] = b
        reports[name + "_grouped"] = y
    reports["intervals"], reports["yearly_effects"] = perturb(reports["annual_grouped"])
    assert (reports["intervals"].groupby(["model", "mode", "panel"]).size() == 52).all()
    checks = [k for r in records.values() for k in r["scores"]]
    counts = dict(
        original_trajectories=sum(k["trajectories"] for k in checks),
        original_scores=sum(k["scores"] for k in checks),
        max_mm=max(k["max_mm"] for k in checks),
    )
    print(counts, flush=True)
    receipt = dict(
        seed=SEED,
        checks=counts,
        source=sha(DEST / "ledger.json"),
        script=sha(HERE / "score_age.py"),
        files={k: save(v, DEST / (k + ".csv")) for k, v in reports.items()},
    )
    print(write(DEST / "receipt.json", receipt))
    print(
        reports["intervals"]
        .query(
            "mode=='combined' and panel=='nine_regions' and model=='short' and reference_age==12 and endpoint in ['D1-30','D1-90']"
        )[["forecast_age", "endpoint", "gain", "sim_low", "sim_high", "positive"]]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
