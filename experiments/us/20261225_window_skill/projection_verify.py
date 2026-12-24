"""Evaluate the supplemental first-week projection on paired daily forecasts."""

import argparse
import numpy as np
import pandas as pd
from projection_issue import GROUPS, settings, audit, dest, case, archived, CHANNELS
from projection import BANDS, METHODS, path, moments, risk
from transfer_ci import sample
from paired_calendar import describe
from verification import statistics, collapse, save_table, ENDPOINTS
from spec import PRIMARY

LABELS = ("D8-30", "D31-90")
TESTS = [(base, "centered", label) for label in LABELS for base in ("early", "lag")]
YEARS = tuple(range(2017, 2026))


class Updated:
    def __init__(self, base, data):
        self._p = base
        self.early = base.pred("early")
        self.update = data["update"][: base.n]
        self.signal = data["signal"][: base.n]
        self.year = base.year
        self.n = base.n
        assert self.signal.shape == (*self.early.shape[:2], len(METHODS))
        assert np.isfinite(self.signal).all() and np.isfinite(self.update).all()
        np.testing.assert_allclose(
            self.signal[..., 0] + self.signal[..., 2], self.signal[..., 3], atol=1e-10
        )

    def pred(self, name):
        return path(self.early, self.update, name)

    def __getattr__(self, name):
        return getattr(self._p, name)


def annual(p, mode):
    masks = p.keep()
    calendar = p.band(p.early)
    results = []
    derivatives = []
    keys = dict(panel=p.case.region, year=p.year, period=mode)
    for name in CHANNELS:
        guess = p.band(p.pred(name))
        stats = statistics(guess, p.yband, masks)
        results.append(
            pd.DataFrame(
                dict(**keys, model=name, endpoint=ENDPOINTS, **collapse(stats))
            )
        )
        if name == "early":
            continue
        for (lo, hi), label in zip(BANDS, LABELS):
            i = ENDPOINTS.index(label)
            assert label == f"D{lo}-{hi}"
            m = masks[..., i]
            v = p.signal[..., METHODS.index(name)]
            e = p.yband[..., i] - calendar[..., i]
            mat = moments(v, e, m)
            assert len(mat) == m.any(0).sum() > 0
            reduction = calendar[..., i] - guess[..., i]

            def avg(x):
                return np.mean(
                    (np.where(m, x, 0.0).sum(0) / np.maximum(m.sum(0), 1))[m.any(0)]
                )

            f = avg(-2 * reduction * e)
            cost = avg(reduction**2)
            diff = avg(e**2 - (e + reduction) ** 2)
            assert abs(f - cost - diff) < 1e-7
            derivatives.append(
                dict(
                    **keys,
                    model=name,
                    endpoint=label,
                    sites=len(mat),
                    starts=int(m.sum()),
                    exposure_rms=float(np.sqrt(mat[:, 2].mean())),
                    product=float(mat[:, 1].mean()),
                    descent=float((mat[:, 1] / risk(mat, 0.0)).mean()),
                    cross=f,
                    cost=cost,
                    mse_gain=diff,
                )
            )
    return pd.concat(results, ignore_index=True), pd.DataFrame(derivatives)


def infer(z, d, regions, folder):
    annual_mean = z.mean(0)
    main = describe(
        annual_mean,
        d.mean(0),
        [("equal", *item) for item in TESTS],
        90,
        "primary",
        ("combined", "within", "years"),
        True,
    )
    main["positive_regions"] = np.tile((z.mean(1) > 0).sum(0), 3)
    area = describe(
        np.concatenate(z, axis=1),
        np.concatenate(d, axis=2),
        [(r, *item) for r in regions for item in TESTS],
        90,
        "regions",
        ("combined",),
        True,
    )
    out = pd.concat([main, area], ignore_index=True)
    save_table(out, "intervals", folder)
    print(
        main[main["mode"] == "combined"][
            [
                "baseline",
                "endpoint",
                "gain",
                "sim_low",
                "sim_high",
                "flip_max_p",
                "positive_regions",
            ]
        ].to_string(index=False)
    )
    return out


def summarize(data, by):
    group = ["panel", "period", "model", "endpoint"]
    g = data[data.year.isin(YEARS)].groupby(group)
    assert g.year.nunique().eq(len(YEARS)).all()
    b = g[by].mean().reset_index()
    avg = b.groupby(group[1:])[by].mean().reset_index().assign(panel="equal")
    return pd.concat([b, avg], ignore_index=True)


def parent(study):
    if study == "calendar":
        from score_calendar import Evaluation
    else:
        from pacific_score import Evaluation
    return Evaluation


def evaluate(study, device):
    audit(study)
    panel = parent(study)
    folder = dest(study)
    results = []
    diagnostics = []
    obs = []
    draws = []
    for reg in GROUPS[study]:
        pts = []
        reps = []
        for y in range(2017, settings(reg)[1] + 1):
            c = case(reg, y)
            stored = archived(c)
            p = Updated(panel(c), stored)
            r, m = annual(p, "standard")
            results.append(r)
            diagnostics.append(m)
            if y in YEARS:
                a, b = sample(p, TESTS, device, 90)
                direct = r.pivot(index="endpoint", columns="model", values="rmse")
                np.testing.assert_allclose(
                    a,
                    [direct.at[k, i] - direct.at[k, j] for i, j, k in TESTS],
                    rtol=0,
                    atol=1e-10,
                )
                assert np.isfinite(b).all()
                pts.append(a)
                reps.append(b)
            if study == "pacific":
                extra, d = annual(Updated(panel(c, "main"), stored), "within_year")
                results.append(extra)
                diagnostics.append(d)
        obs.append(np.stack(pts))
        draws.append(np.stack(reps))
        print("verified", reg, flush=True)
    scores = pd.concat(results, ignore_index=True)
    stats = pd.concat(diagnostics, ignore_index=True)
    keep = scores.endpoint.isin(["D1", "D1-7", "D8-30", *PRIMARY])
    save_table(scores[keep], "annual", folder)
    save_table(summarize(scores, ["rmse", "bias", "mae", "mse"]), "means", folder)
    save_table(stats, "products", folder)
    save_table(
        summarize(
            stats, ["exposure_rms", "product", "descent", "cross", "cost", "mse_gain"]
        ),
        "gradients",
        folder,
    )
    infer(np.stack(obs), np.stack(draws), GROUPS[study], folder)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("study", choices=GROUPS)
    args.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    a = args.parse_args()
    evaluate(a.study, a.device)
