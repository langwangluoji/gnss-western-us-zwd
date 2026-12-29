"""Audit public GNSS diagnostics independently of local predictions and GPU code."""

import pandas as pd
from verify_public import csv, read, check, verify_files
from verify_real import close, inputs, MODELS


def temporal(detail):
    verify_files("temporal_results")
    t = csv("temporal_results/decomposition.csv")
    layouts = csv("temporal_results/layouts.csv")
    assert len(t) == 56 and len(layouts) == 168 and (t.codes == 211).all()
    assert (t.codes == (t.improved_codes + t.tied_codes + t.worse_codes)).all()
    close(t.delta_mm, t.bias_term_mm + t.between_month_mm + t.within_month_mm)
    close(layouts.delta_mm, (layouts.delta17_mm + layouts.delta42_mm) / 2)
    for row in t.itertuples():
        a, b = row.contrast.split("-")
        col = f"h{row.h}" if row.h else "now"
        points = detail.pivot(index=["layout", "seed"], columns="model", values=col)
        diff = (points[a] - points[b]).unstack()
        close(diff.to_numpy().mean(), row.delta_mm)
        w = (
            layouts[(layouts.h == row.h) & (layouts.contrast == row.contrast)]
            .set_index("layout")
            .loc[diff.index]
        )
        close(diff, w[["delta17_mm", "delta42_mm"]])
        close(w.leave_out_mm, (3 * row.delta_mm - w.delta_mm) / 2)


def changed(detail):
    data = verify_files("real_diagnostics")
    assert data["exact_replays"] == 12
    frames = {
        k: csv("real_diagnostics/" + k + ".csv")
        for k in (
            "changes",
            "actions",
            "orientation",
            "coefficients",
            "reliability",
            "differences",
            "marginals",
        )
    }
    assert [len(v) for v in frames.values()] == [96, 384, 24, 8, 84, 60, 144]
    u = frames["changes"]
    close(u.odd + u.even + u.rest, u.mse_delta_mm2)
    ids = ["model", "seed", "layout", "h"]
    v = u[u.group == "all"].set_index(ids).sort_index()
    sub = u[u.group != "all"].copy()
    for col in ["odd", "even", "rest", "mse_delta_mm2"]:
        subtotal = (sub[col] * sub.n).groupby([sub[k] for k in ids]).sum()
        close(subtotal / v.n, v[col])
    # Targets can be missing at individual leads. Check against the separately
    # aggregated marginal scores, including the six repeated seed/layout runs.
    panel = frames["marginals"].query("seed=='both'")
    for h, period in ((0, "now"), (6, "h6")):
        counts = panel[panel.period == period]
        assert len(counts) == 6 and counts.cases.nunique() == 1
        assert (counts.records == 6 * counts.cases).all()
        n = int(counts.cases.iloc[0])
        assert n == {0: 33214, 6: 33176}[h] and (v.xs(h, level="h").n == n).all()
    o = frames["orientation"].set_index(ids).sort_index()
    close(o.signed - o.unsigned, v.mse_delta_mm2)
    close(o.signed - o.U0, o.adjusted)
    close(o.label_average, (o.unsigned + o.U_swapped) / 2)
    close(o.label_average, o.U0 + o.U_term)
    a = frames["actions"]
    close(a.after - a.original, a.macro_delta_mm)
    zero = a[a.action == "no_odd"].set_index(ids + ["group"]).sort_index()
    flip = a[a.action == "reverse"].set_index(ids + ["group"]).sort_index()
    close(zero.mse_delta_mm2, 2 * zero.odd_alignment_mm2 - zero.odd_energy_mm2)
    close(flip.mse_delta_mm2, 4 * flip.odd_alignment_mm2)
    close(flip.rms_mm, 2 * zero.rms_mm)
    close(zero.rms_mm**2, zero.odd_energy_mm2)
    z = zero.xs("all", level="group")
    close(z.odd_energy_mm2, o.S_term)
    close(z.mse_delta_mm2, o.S0 - o.signed)
    for row in z.reset_index().itertuples():
        x = detail.set_index(ids[:-1]).loc[row.model, row.seed, row.layout]
        close(x["now" if row.h == 0 else "h6"], row.original)
    weights = frames["coefficients"]
    assert (weights[["w1", "w3", "w6"]] > 0).all().all()
    assert (weights.gate_abs <= weights.gate_rms).all() and (
        weights.gate_rms <= 1
    ).all()
    for kind, old, key in [
        ("marginals", "calibration", ["model", "seed", "period"]),
        ("differences", "joint", ["model", "contrast", "law"]),
    ]:
        olddata = csv(f"../20261229_attention_field/{old}_results/{kind}.csv")

        def base(d):
            return d[d.model.isin(MODELS[:2])].set_index(key).sort_index()

        left, right = base(frames[kind]), base(olddata)
        assert left.index.equals(right.index)
        close(left[right.columns], right)
        tab = frames[kind]
        assert (tab.coverage50 <= tab.coverage90).all() and (
            tab.coverage90 <= tab.coverage95
        ).all()
        assert (tab.sigma_mean_mm > 0).all() and (tab.crps_mm > 0).all()


def cost():
    data = read("real_diagnostics/cost.json")
    for tag, k in dict(
        panel="real_results/scores.json",
        script="cost_motion.py",
        plan="diagnostic_plan.json",
        prior="../20261229_attention_field/real_cost.py",
    ).items():
        check(k, data["sources"][tag])
    assert data["origins"] == 48 and data["warmup"] == 8
    tab = pd.DataFrame(data["rows"])
    assert set(tab.model) == set(MODELS) and set(tab.queries) == {1, 64, 223}
    assert len(tab) == 36 and not tab.duplicated(["model", "seed", "queries"]).any()
    assert (tab.peak_MiB > 0).all() and (tab.p90_ms >= tab.median_ms).all()
    for r in tab.itertuples():
        base = 471883 if r.model.startswith("111") else 472317
        assert r.parameters == base + 17 * ("_" in r.model)


def support():
    info = verify_files("support")
    x = csv("support/counts.csv").set_index(["layout", "metric"]).sort_index()
    assert len(info["masks"]) == 3
    for name in [*info["masks"], "pooled"]:
        block = x.loc[name]
        assert (block.n == (120420 if name == "pooled" else 40140)).all()
        assert block.loc["reports", "maximum"] <= 208
        for key in ("rectangles", "products", "eligible"):
            close(
                block.loc[key, "mean"],
                sum(block.loc[f"{key}_{k}", "mean"] for k in (1, 3, 6)),
            )
        close(
            block.loc["retained_pooled", "mean"],
            2 * block.loc["rectangles", "mean"] / block.loc["products", "mean"],
        )
        assert (
            0
            <= block.loc["retained", "minimum"]
            <= block.loc["retained", "maximum"]
            <= 1
        )
    y = x.loc["pooled"]
    separate = x.drop("pooled", level="layout").groupby("metric")
    close(y["zero"].dropna(), separate["zero"].sum().loc[y["zero"].dropna().index])
    check = y.drop(index="retained_pooled")
    close(check["mean"], separate["mean"].mean().loc[check.index])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O")
    _, tables = inputs()
    detail = tables["detail"].query("density==20")
    temporal(detail)
    changed(detail)
    cost()
    support()
    print(
        "Checked all 56 lead contrasts, 12 replays, intervention identities, native uncertainty and 36 cost rows"
    )
