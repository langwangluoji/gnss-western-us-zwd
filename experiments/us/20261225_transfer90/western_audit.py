"""Explain apparent long-horizon skill in the original panel using fixed fitted weights."""

import time

import numpy as np
import pandas as pd
import torch
from switches import GROUPS, alternatives, member, switch, weights
from transfer_setup import HERE, ROOT
from diagnostics import centered, weighted
from forecast import Model, reference_data, setup
from freeze import require_seal
from spec import Case, PRIMARY, YEARS, BANDS
from verification import ENDPOINTS, Panel, save_table

POINTS = ("D1", "D1-7", "D8-30", *PRIMARY)
IX = [ENDPOINTS.index(k) for k in POINTS]
DEST = ROOT / "diagnostic"


def scores(p, forecast):
    return p.band(forecast)[:, :, IX]


def evaluate(p, predictions):
    keep = p.keep()[:, :, IX]
    y = p.yband[:, :, IX]
    rows = []
    for k, name in zip(range(len(POINTS)), POINTS):
        valid = keep[:, :, k]
        truth = y[:, :, k]
        rad = truth - predictions["season"][:, :, k]
        for model, pred in predictions.items():
            e = pred[:, :, k] - truth
            d = e + rad
            v = lambda a: weighted(a, valid)
            rmse = np.sqrt(
                np.where(valid, e * e, 0.0).sum(0) / np.maximum(1, valid.sum(0))
            )
            rmse = rmse[valid.any(0)].mean()
            assert abs(v(rad * rad) - v(e * e) - v(d * (2 * rad - d))) < 1e-8
            rows.append(
                dict(
                    region=p.case.name,
                    year=p.year,
                    endpoint=name,
                    model=model,
                    rmse=rmse,
                    mse=v(e * e),
                    bias=v(e),
                    cross=v(2 * rad * d),
                    cost=v(d * d),
                    delta=v(d * (2 * rad - d)),
                    records=int(valid.sum()),
                    sites=int(valid.any(0).sum()),
                )
            )
    return pd.DataFrame(rows)


def process(m, region, yr):
    case = Case(region, yr)
    z, recent, r, q, orig = reference_data(case)
    f = setup(z, recent, r, q, orig)
    current = member(m, f)
    original = case.read("gru")
    gap = np.max(np.abs(current - original))
    assert gap < 1.0e-4
    p = Panel(case)
    predictions = {
        k: scores(p, p.pred(k))
        for k in [
            "season",
            "harmonic",
            "split",
            "twelve",
            "persistence",
            "gru",
            "ridge",
        ]
    }
    null = {**f, "bank": np.zeros_like(f["bank"]), "tail": np.zeros_like(f["tail"])}
    predictions["gru_zero"] = scores(p, member(m, null)[: p.n])
    averaged = []
    perturbed = []
    valid = p.keep()[..., IX]
    y = p.yband[..., IX]
    for lag, alt in alternatives(f, z, recent, r, q):
        mse = []
        for mask in range(8):
            pred = (
                scores(p, member(m, switch(f, alt, mask))[: p.n])
                if mask < 7
                else predictions["gru"]
            )
            if mask == 0:
                averaged.append(pred)
                predictions[f"gru_prev{lag // 365}"] = pred
            loss = (pred - y) ** 2
            mse.append(
                [weighted(loss[:, :, j], valid[:, :, j]) for j in range(len(IX))]
            )
        perturbed.append(mse)
    mse = np.mean(perturbed, axis=0)
    effect = weights() @ mse
    np.testing.assert_allclose(effect.sum(0), mse[0] - mse[7], atol=1.0e-8)
    predictions["gru_history"] = np.mean(averaged, axis=0)
    df = evaluate(p, predictions)
    inc = pd.DataFrame(
        dict(
            region=region,
            year=yr,
            endpoint=POINTS,
            max_replay_mm=gap,
            average_old_mse=mse[0],
            current_mse=mse[7],
            delta=mse[0] - mse[7],
            **dict(zip(GROUPS, effect)),
        )
    )
    dates = p.dates
    complete = p.keep(mode="complete")[:, :, IX]
    summary = dict(
        dates=dates, truth=y, complete=complete, models=predictions, stations=p.names
    )
    return df, inc, summary


def aligned(region, panels):
    records = []
    for p in panels:
        np.testing.assert_array_equal(p["stations"], panels[0]["stations"])
    for i, endpoint in enumerate(POINTS):
        s, t = BANDS[endpoint]
        keys = [
            list(
                zip(
                    p["dates"].strftime("%m%d"),
                    (p["dates"] + pd.Timedelta(days=t)).strftime("%m%d"),
                )
            )
            for p in panels
        ]
        domain = sorted(set().union(*keys))
        x = [np.array([domain.index(d) for d in days]) for days in keys]
        shape = (len(panels), len(domain), len(p["stations"]))
        y = np.zeros(shape)
        valid = np.zeros(shape, bool)
        for j, p in enumerate(panels):
            y[j, x[j]] = p["truth"][..., i]
            valid[j, x[j]] = p["complete"][..., i]
        data = {}
        for model in [
            "season",
            "harmonic",
            "split",
            "twelve",
            "gru",
            "gru_zero",
            "gru_prev1",
            "gru_history",
        ]:
            a = np.zeros(shape)
            for j, p in enumerate(panels):
                a[j, x[j]] = p["models"][model][..., i]
            data[model] = a
        for base, model in [
            ("season", "gru"),
            ("season", "gru_zero"),
            ("season", "gru_history"),
            ("season", "split"),
            ("harmonic", "gru"),
            ("twelve", "gru"),
            ("gru_prev1", "gru"),
            ("gru_history", "gru"),
        ]:
            z = centered(
                y - data[base], data[model] - data[base], valid.copy(), min_events=2
            )
            if z:
                records.append(
                    dict(
                        region=region,
                        endpoint=endpoint,
                        baseline=base,
                        model=model,
                        **z,
                    )
                )
    return pd.DataFrame(records)


def main():
    require_seal()
    torch.set_num_threads(3)
    m = Model()
    z = time.monotonic()
    DEST.mkdir(exist_ok=True, parents=True)
    all_rows = []
    deltas = []
    centered_rows = []
    for reg in ["original", "additional", "balloon"]:
        series = []
        for yr in YEARS:
            d, e, summary = process(m, reg, yr)
            all_rows.append(d)
            deltas.append(e)
            series.append(summary)
            print(
                reg,
                yr,
                round(time.monotonic() - z, 2),
                e.delta.round(2).to_list(),
                flush=True,
            )
        centered_rows.append(aligned(reg, series))
    df = pd.concat(all_rows, ignore_index=True)
    responses = pd.concat(deltas, ignore_index=True)
    scores0 = (
        df.groupby(["region", "endpoint", "model"])[
            ["rmse", "mse", "bias", "delta", "cost", "cross"]
        ]
        .mean()
        .reset_index()
    )
    save_table(pd.concat(centered_rows, ignore_index=True), "date_contrasts", HERE)
    save_table(df, "counterfactual_years", HERE)
    save_table(responses, "swaps", HERE)
    save_table(scores0, "counterfactuals", HERE)
    print("Done", round(time.monotonic() - z, 1), flush=True)


if __name__ == "__main__":
    main()
