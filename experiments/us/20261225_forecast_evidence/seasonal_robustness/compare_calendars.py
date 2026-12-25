"""Report all original and matched contrasts, retaining each region and year."""

from score_replay import (
    HERE,
    Z,
    Y,
    H,
    BASE,
    OLDER,
    COHORTS,
    OUTPUT,
    CACHE,
    LEDGER,
    years,
    load,
    write,
    table,
    digest,
    pd,
    np,
    signature,
    COMPARISON,
    COLUMNS,
    BANDS,
    FIELDS,
    SCORES,
    array,
    difference,
)
from intervals import combine, intervals, signflip

SET = {"western": [OLDER], "nine_regions": COHORTS}
SEED = 2026122508
PAIRS = Z / "calendar_changes/evidence/differences_years.csv"


def get_data():
    ledger = load(LEDGER)
    assert ledger["inputs"] == signature()
    assert ledger["trace"] == digest(OUTPUT / "checks.csv")
    data = {}
    for group in SET.values():
        for key in group:
            f = CACHE / ("scores_" + "_".join(key))
            name = f / "receipt.json"
            assert ledger["receipts"][f.name] == digest(name)
            info = load(name)
            assert all(v == digest(f / k) for k, v in info["files"].items())
            read = lambda tag: pd.read_csv(
                f / (tag + ".csv"), float_precision="round_trip"
            )
            data[key] = (read("annual"), read("pairs"), np.load(f / "draws.npy"))
    return data


def geographical(group, frame, keys, columns):
    assert set(zip(frame.study, frame.region)) == set(group)
    assert not frame.duplicated(keys + ["study", "region"]).any()
    rows = frame.groupby(keys)
    assert rows.size().eq(len(group)).all()
    ok = rows.sites.min() > 0
    out = frame.groupby(keys + ["region"])[columns].mean().groupby(keys)[columns].mean()
    out = out.join(rows[["sites", "records"]].sum())
    out.loc[~ok, columns] = np.nan
    out.loc[~ok, ["sites", "records"]] = 0
    return out.reset_index()


def summary(frame, keys, fields):
    group = frame.groupby(keys)
    v = group[fields].mean()
    v["available"] = group[fields[0]].count()
    v["planned"] = group.size()
    v["site_cells"] = group.sites.sum()
    v["records"] = group.records.sum()
    return v


def control(frame):
    out = summary(frame, ["background", "endpoint"], list(SCORES))
    for term in ["season", "combined", "correction"]:
        out[term + "_skill"] = 1 - out[term + "_mse"] / out.observed_mse
    out["pairing_ratio"] = out.pairing / out.observed_mse
    out["gain_over_season"] = 1 - out.combined_mse / out.season_mse
    identity = out.season_skill + out.correction_skill + out.pairing_ratio
    np.testing.assert_allclose(out.combined_skill, identity, rtol=0.0, atol=1.0e-10)
    return out


def yearly_changes(t, labels):
    d = control(t)
    r = pd.concat([control(t[(t.a != y) & (t.b != y)]) for y in labels])
    span = (
        r[["season_skill", "correction_skill", "combined_skill", "gain_over_season"]]
        .groupby(level=[0, 1])
        .agg(["min", "max"])
    )
    span.columns = ["_".join(p) for p in span.columns]
    return d.join(span).reset_index()


def distribution(yearly, samples, pop):
    periods = years(SET[pop][0])
    e = np.stack([array(yearly[yearly.year == k]) for k in periods])
    obs = difference(e).reshape(len(periods), -1)
    w = difference(samples).reshape(len(periods), samples.shape[1], -1)
    pairs = pd.DataFrame(
        [(*key, "D1-" + str(l)) for l in BANDS for key in COMPARISON],
        columns=["baseline", "model", "contrast", "background", "endpoint"],
    )
    draws = combine(obs, w, SEED)
    annual = []
    for i, y in enumerate(periods):
        annual.append(pairs.assign(year=y, gain=obs[i]))
    flip, guard = signflip(obs)
    out = []
    for mode, d in draws.items():
        fields = intervals(obs, d)
        assert len(pairs) == 22
        out.append(
            pairs.assign(
                **fields, flip=flip, flip_max=guard, mode=mode, replicates=len(d)
            )
        )
    return pd.concat(out, ignore_index=True), pd.concat(annual, ignore_index=True)


def check(t):
    earlier = pd.read_csv(PAIRS).query(
        "support=='standard' and model=='short' and lag==0 and panel=='nine_regions'"
    )
    a = t[(t.background == "S") & (t.panel == "nine_regions")]
    d = a.merge(
        earlier, on=["endpoint", "a", "b"], validate="one_to_one", suffixes=("", "_old")
    )
    assert len(d) == len(a) == 72
    diff = {}
    for k, prev in zip(
        [*SCORES, "records", "sites"],
        [
            "target_sq",
            "season_sq",
            "model_sq",
            "change_sq",
            "interaction",
            "cases",
            "sites_old",
        ],
    ):
        diff[k] = float(abs(d[k] - d[prev]).max())
        assert diff[k] < 1.0e-6
    # The previous annual scores were also checked, before pooling, in score_replay.
    return dict(repeated=len(d), maximum=diff)


def summarize(data, group, pop):
    levels = pd.concat([data[k][0] for k in group])
    changes = pd.concat([data[k][1] for k in group])
    samples = np.mean(
        [
            np.mean([data[k][2] for k in group if k[1] == r], axis=0)
            for r in dict.fromkeys(r0 for g, r0 in group)
        ],
        axis=0,
    )
    ky = ["support", "model", "endpoint"]
    q = geographical(group, levels, [*ky, "year"], list(FIELDS))
    p = geographical(group, changes, ["background", "endpoint", "a", "b"], list(SCORES))
    z = summary(q, ky, list(FIELDS)).reset_index()
    s = yearly_changes(p, years(group[0]))
    ci, yr = distribution(q, samples, pop)
    return dict(
        annual=q,
        calendar_pairs=p,
        levels=z,
        changes=s,
        intervals=ci,
        annual_gains=yr,
        by_list=levels,
    )


def run():
    data = get_data()
    groups = [
        {k: v.assign(panel=name) for k, v in summarize(data, group, name).items()}
        for name, group in SET.items()
    ]
    d = {k: pd.concat([g[k] for g in groups], ignore_index=True) for k in groups[0]}
    checks = check(d["calendar_pairs"])
    print(checks)
    files = {k: table(OUTPUT / (k + ".csv"), v) for k, v in d.items()}
    doc = dict(
        checks=checks,
        summary=files,
        signature=signature(),
        previous=digest(PAIRS),
        ledger=digest(LEDGER),
        script=digest(HERE / "compare_calendars.py"),
        seed=SEED,
    )
    print(write(OUTPUT / "summary.json", doc))
    print(
        d["intervals"]
        .query("mode=='combined' and contrast=='early'")[
            [
                "panel",
                "endpoint",
                "background",
                "gain",
                "sim_low",
                "sim_high",
                "positive",
            ]
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
