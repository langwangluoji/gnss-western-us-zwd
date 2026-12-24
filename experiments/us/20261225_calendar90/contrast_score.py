"""Late-lead amplitude and uncertainty analysis, conditional on the locked calendar."""

import numpy as np
import pandas as pd
from scipy.special import ndtri

from archive_design import DOMAINS, YEARS, EXTRA
from issue_set import Trial
from contrast_issue import read, restore
from contrast_state import LAW, POINT
from score_calendar import Evaluation, EVIDENCE
from compare import windows
from verification import ENDPOINTS, save_table, statistics, collapse
from probability import rectified_gaussian
from diagnostics import weighted
from resampling import station_stat
from intervals import blocks, REPS
from paired_calendar import describe

END = "D31-90"
CONTRASTS = (
    ("calendar", "scaled", "rmse"),
    ("calendar", "within", "rmse"),
    ("var_base", "var_current", "crps"),
)
ALL_POINTS = ("calendar", *POINT)


def interval_metrics(mu, sigma, y):
    assert sigma.min() > 0.0 and np.isfinite(sigma).all()
    out = dict(crps=rectified_gaussian(mu, sigma, y))
    for level in (50, 90):
        width = sigma * ndtri(0.5 + level / 200.0)
        low = np.maximum(0.0, mu - width)
        high = mu + width
        out[f"cover{level}"] = ((y >= low) & (y <= high)).astype(float)
        out[f"width{level}"] = high - low
        gap = np.maximum(low - y, 0.0) + np.maximum(y - high, 0.0)
        out[f"is{level}"] = high - low + 2.0 / (1.0 - level / 100.0) * gap
    return out


def score(p, d, reps=REPS):
    j = ENDPOINTS.index(END)
    keep = p.keep(mode="complete")[..., j]
    full = p.keep()[..., j]
    assert keep.any() and (keep <= full).all()
    cycle = p.pred("calendar")[..., 30:]
    sd = windows(p.scale)[..., 30:]
    y = p.yband[..., j]
    valid = p.valid[..., 30:]
    n = np.maximum(valid.sum(-1), 1)

    def average(a):
        return np.where(valid, a, 0.0).sum(-1, dtype="f8") / n

    base = average(cycle)
    outcomes = {}
    point = []
    for k in ALL_POINTS:
        v = cycle if k == "calendar" else restore(cycle, sd, d[k])
        a = average(v)
        if k == "original":
            np.testing.assert_allclose(
                a, average(p.pred("dynamic")[..., 30:]), atol=0.0004, rtol=0.0
            )
        err = y - a
        delta = a - base
        outcomes[k] = err**2
        for mode, ok in (("complete", keep), ("standard", full)):
            st = statistics(a[..., None], y[..., None], ok[..., None])
            result = {key: val[0] for key, val in collapse(st).items()}
            align = weighted(2 * (y - base) * delta, ok)
            cost = weighted(delta**2, ok)
            reduction = weighted((y - base) ** 2 - err**2, ok)
            np.testing.assert_allclose(align - cost, reduction, atol=1.0e-8)
            point.append(
                dict(
                    panel=p.case.region,
                    year=p.year,
                    model=k,
                    mode=mode,
                    **result,
                    cross=align,
                    cost=cost,
                    amplitude=np.sqrt(cost),
                    gain_mse=reduction,
                )
            )
    prob = []
    for k in LAW:
        sigma = sd.mean(-1, dtype="f8") * d[k]
        m = interval_metrics(base, sigma, y)
        outcomes[k] = m["crps"]
        prob.append(
            dict(
                panel=p.case.region,
                year=p.year,
                law=k,
                sites=int(keep.any(0).sum()),
                records=int(keep.sum()),
                **{name: weighted(v, keep) for name, v in m.items()},
            )
        )
    values = []
    sims = []
    weights = blocks(p.year, p.n, 90, reps)
    for stags, root in [
        (("calendar", "scaled", "within"), True),
        (("var_base", "var_current"), False),
    ]:
        z = np.stack([outcomes[k] for k in stags], -1)
        mask = np.broadcast_to(keep[..., None], z.shape)
        obs = station_stat(z, mask, np.ones((1, len(z))), root=root)[0]
        draw = station_stat(z, mask, weights, root=root)
        values.extend(obs[:1] - obs[1:])
        sims.append(draw[:, :1] - draw[:, 1:])
    return point, prob, np.asarray(values), np.concatenate(sims, axis=1)


def main():
    pts = []
    prob = []
    obs = []
    ds = []
    for reg in DOMAINS:
        values = []
        draws = []
        for y in (*YEARS, EXTRA):
            c = Trial(reg, y)
            rows, d, p, v = score(Evaluation(c), read(c))
            pts.extend(rows)
            prob.extend(d)
            if y in YEARS:
                values.append(p)
                draws.append(v)
        obs.append(np.stack(values))
        ds.append(np.stack(draws))
        print("alternate responses", reg, flush=True)
    save_table(pd.DataFrame(pts), "contrast_records", EVIDENCE)
    save_table(pd.DataFrame(prob), "contrast_laws", EVIDENCE)
    keys = [("equal", a, b, END) for a, b, m in CONTRASTS]
    out = describe(
        np.mean(obs, axis=0),
        np.mean(ds, axis=0),
        keys,
        90,
        "supplement",
        ("combined", "years"),
        True,
    )
    separate = describe(
        np.concatenate(obs, axis=1),
        np.concatenate(ds, axis=2),
        [(r, a, b, END) for r in DOMAINS for a, b, m in CONTRASTS],
        90,
        "supplement_regions",
        ("combined",),
        True,
    )
    df = pd.concat([out, separate], ignore_index=True)
    df["metric"] = df.model.map({b: m for a, b, m in CONTRASTS})
    save_table(df, "contrast_intervals", EVIDENCE)
    print(
        out[["mode", "model", "gain", "sim_low", "sim_high", "positive"]].to_string(
            index=False
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
