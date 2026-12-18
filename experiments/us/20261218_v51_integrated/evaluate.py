from learn import *
from blocks import summarise
from scipy.special import erf
from collections import defaultdict
import warnings

warnings.filterwarnings("ignore", message="Mean of empty slice")


@t.inference_mode()
def run():
    weights = pd.read_csv(here / "weights.csv").set_index(["arm", "seed"]).sha
    models = {}
    for (arm, seed), digest in weights.items():
        path = out / f"{arm}_{seed}.pt"
        assert sha(path) == digest
        m = Gate(arm)
        m.load_state_dict(t.load(path, weights_only=True))
        models[arm, seed] = m.eval()
    old = pd.read_csv(prev / "window_scores.csv").set_index(["case", "hours", "method"])
    scores = []
    strata = []
    audit = []
    for (a, b, w, seed, k), x, y, vel in records(False):
        d, l, p = t.from_numpy(y).unbind(-1)
        label = f"{a}_{b}"
        for arm in arms:
            mu, s, weight = models[arm, seed](t.from_numpy(x), d, l)
            assert (s > 0).all() and mu.isfinite().all()
            e = (mu + p).numpy()
            np.save(out / f"{label}_{w}_{seed}_{k}_{arm}.npy", e)
            s = s.numpy().astype(float)
            u = e / s
            crps = e * erf(u / np.sqrt(2)) + s * (
                np.sqrt(2 / np.pi) * np.exp(-0.5 * u**2) - 1 / np.sqrt(np.pi)
            )
            for lead, j in [("now", [0]), ("future", list(range(1, 7))), ("h6", [6])]:
                v = u[..., j]

                def avg(z):
                    return np.nanmean(np.where(np.isfinite(v), z, np.nan))

                rmse = np.sqrt(np.nanmean(e[..., j].astype(float) ** 2, axis=0))
                scores.append(
                    [
                        label,
                        w,
                        seed,
                        k,
                        arm,
                        lead,
                        np.nanmean(rmse),
                        avg(crps[..., j]),
                        avg(abs(v) < 1.644854),
                        avg(3.289708 * s[..., j]),
                        avg(weight.numpy()[..., j]),
                        avg(0.5 * v * v + np.log(s[..., j]) + 0.5 * np.log(2 * np.pi)),
                    ]
                )
                height = geo["dev"][:, 2] * 3000
                for name, mask in [
                    ("low", height < 500),
                    ("mid", (height >= 500) & (height < 1500)),
                    ("high", height >= 1500),
                ]:
                    strata.append(
                        [label, w, seed, k, arm, lead, name, np.nanmean(rmse[mask])]
                    )
        if w != 6:
            tag = "warm" if w else "cold"
            pre = "" if (a, w) == (4, 0) else f"{a}_{b}_{tag}_"
            with checked(cache / f"arrive_{pre}{seed}_{k}_0.{a}.npz") as z:
                e, s = np.moveaxis(z["direct"].astype(float), -1, 0)
                u = e / s
                crps = e * erf(u / np.sqrt(2)) + s * (
                    np.sqrt(2 / np.pi) * np.exp(-0.5 * u * u) - 1 / np.sqrt(np.pi)
                )
                audit.append(
                    [
                        label,
                        w,
                        seed,
                        k,
                        np.nanmean(crps[..., 1:]),
                        np.nanmean(
                            np.where(
                                np.isfinite(u[..., 1:]),
                                abs(u[..., 1:]) < 1.644854,
                                np.nan,
                            )
                        ),
                    ]
                )
    df = pd.DataFrame(
        scores,
        columns="case hours seed layout arm lead rmse crps cov90 width direct_weight nll".split(),
    )
    agg = (
        df.groupby(["case", "hours", "arm", "lead"])
        .mean(numeric_only=True)
        .drop(columns=["seed", "layout"])
    )
    for (label, w, arm, lead), row in agg.iterrows():
        if arm in ("direct_cal", "constant"):
            expected = old.loc[
                (label, w, "direct" if arm == "direct_cal" else "split"),
                {"now": "h0", "future": "future", "h6": "h6"}[lead],
            ]
            assert abs(expected - row.rmse) < 1e-5
    for name, table in [
        ("scores", df),
        ("summary", agg.reset_index()),
        (
            "terrain",
            pd.DataFrame(
                strata, columns="case hours seed layout arm lead group rmse".split()
            ),
        ),
        (
            "raw_direct",
            pd.DataFrame(audit, columns="case hours seed layout crps cov90".split()),
        ),
    ]:
        table.to_csv(here / (name + ".csv"), index=False, float_format="%.8f")
    print(
        agg.reset_index()
        .query("lead=='future'")
        .pivot(index=["case", "hours"], columns="arm", values="rmse")
        .round(4)
        .to_string(),
        flush=True,
    )


def pairs():
    rows = []
    overall = defaultdict(list)
    for a, b in cases:
        for w in [0, 6, 336]:
            S = {}
            for arm in arms + ["simple", "pooled"]:
                paths = [
                    out / f"{a}_{b}_{w}_{seed}_{k}_{arm}.npy"
                    for seed in (17, 42)
                    for k in (20261210, 20261211, 20261212)
                ]
                e = np.stack([np.load(p) for p in paths]).reshape(2, 3, 180, 223, 7)
                if arm == "direct_cal":
                    mask = np.isfinite(e)
                assert np.array_equal(mask, np.isfinite(e))
                S[arm] = summarise(e)
            for method in ["flow", "gate", "no_geo", "simple"]:
                for ref in arms + ["simple", "pooled"]:
                    if method == ref:
                        continue
                    v, tm, sp = [x - y for x, y in zip(S[method], S[ref])]
                    overall[method, ref].append((w, v, tm, sp))
                    for i, lead in enumerate(["now", "future", "h6"]):
                        rows.append(
                            [
                                f"{a}_{b}",
                                w,
                                method,
                                ref,
                                lead,
                                *v[:, i],
                                v[:, i].mean(),
                                *np.quantile(tm[:, i], [0.025, 0.975]),
                                *np.quantile(sp[:, i], [0.025, 0.975]),
                            ]
                        )
            print(a, w, flush=True)
    for (method, ref), g in overall.items():
        for w in [-1, 0, 6, 336]:
            v, tm, sp = [
                np.mean([r[i] for r in g if w == -1 or r[0] == w], axis=0)
                for i in [1, 2, 3]
            ]
            for i, lead in enumerate(["now", "future", "h6"]):
                rows.append(
                    [
                        "all",
                        w,
                        method,
                        ref,
                        lead,
                        *v[:, i],
                        v[:, i].mean(),
                        *np.quantile(tm[:, i], [0.025, 0.975]),
                        *np.quantile(sp[:, i], [0.025, 0.975]),
                    ]
                )
    pd.DataFrame(
        rows,
        columns="case hours arm ref lead seed17 seed42 delta tlo thi slo shi".split(),
    ).to_csv(here / "pairs.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    from simple import run as baseline

    run()
    baseline()
    baseline(True)
    pairs()
