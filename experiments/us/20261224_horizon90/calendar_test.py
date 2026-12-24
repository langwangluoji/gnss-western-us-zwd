"""Weekly reductions and year reassignment on an identical calendar support."""

from itertools import permutations

import numpy as np
import pandas as pd
from diagnostics import CORE, weighted
from spec import BANDS, Case, YEARS
from verification import ENDPOINTS, Panel, collapse, statistics, save_table, VERIFY

PERMS = list(permutations(range(4)))
PAIRS = (
    ("season", "split"),
    ("season", "ridge"),
    ("aligned", "innovation"),
    ("terrain", "terrain_fast"),
    ("terrain", "free"),
)


def comparable(years, key):
    end = BANDS[key][-1]
    indices = []
    for p in years:
        start = p.dates.strftime("%m%d")
        finish = (p.dates + pd.Timedelta(days=end)).strftime("%m%d")
        current = pd.Index(start + "_" + finish)
        assert current.is_unique
        indices.append(current)
    common = indices[0]
    for idx in indices[1:]:
        common = common.intersection(idx)
    assert len(common) > 150
    return [x.get_indexer(common) for x in indices]


def reassign(actual, predicted, mask):
    """Reassign whole weather years in the same way at every site; descriptive ranks."""
    assert actual.shape == predicted.shape and len(actual) == 4
    e = actual - actual.mean(axis=0, keepdims=True)
    d = predicted - predicted.mean(axis=0, keepdims=True)
    cost = weighted((d * d).mean(0), mask)
    den = weighted((e * e).mean(0), mask)
    # This is an error-correction diagnostic, not a new model or p value.
    values = []
    for order in PERMS:
        cross = weighted((e * d[list(order)]).mean(0), mask)
        values.append(2 * cross - cost)
    assert abs(np.mean(values) + cost) < 1.0e-7
    return dict(
        site_dates=int(mask.sum()),
        sites=int(mask.any(0).sum()),
        variance=den,
        cost=cost,
        actual=values[0],
        skill=values[0] / den if den > 0 else np.nan,
        alternative_mean=np.mean(values[1:]),
        rank=1 + int(np.sum(np.array(values[1:]) > values[0] + 1.0e-10)),
        low=min(values),
        high=max(values),
        n_permutations=len(PERMS),
    )


def shuffle(panels):
    for p in panels:
        assert np.array_equal(p.names, panels[0].names)
    rows = []
    for key in CORE:
        j = ENDPOINTS.index(key)
        indices = comparable(panels, key)
        for mode in ("standard", "complete"):
            valid = np.stack(
                [p.keep(mode=mode)[i, :, j] for p, i in zip(panels, indices)]
            ).all(0)
            valid &= valid.sum(0) >= 10
            if not valid.any():
                continue
            truth = np.stack([p.yband[i, :, j] for p, i in zip(panels, indices)])
            a, b = BANDS[key]
            for base, model in PAIRS:
                # Standard available-day support for each year can differ. The strict
                # complete sensitivity has exactly the same set of lead days.
                preds = []
                for p, i in zip(panels, indices):
                    v = p.valid[..., a - 1 : b]

                    def avg(k):
                        return (
                            np.where(v, p.pred(k)[..., a - 1 : b], 0.0).sum(
                                -1, dtype=float
                            )
                            / np.maximum(1, p.count[..., j])
                        )[i]

                    u = avg(base)
                    preds.append([u, avg(model) - u])
                e = truth - np.asarray([v[0] for v in preds])
                d = np.asarray([v[1] for v in preds])
                x = reassign(e, d, valid)
                rows.append(
                    dict(
                        region=panels[0].case.name,
                        endpoint=key,
                        mode=mode,
                        baseline=base,
                        model=model,
                        **x,
                    )
                )
    return rows


def weekly(p):
    rows = []
    pred = {
        k: p.pred(k)
        for k in (
            "split",
            "season",
            "persistence",
            "fast_only",
            "ridge",
            "innovation",
            "aligned",
            "terrain",
            "terrain_fast",
            "free",
        )
    }
    for start in range(0, 90, 7):
        stop = min(90, start + 7)
        m = p.valid[..., start:stop]
        n = m.sum(-1)
        ok = n >= 0.8 * (stop - start)
        ok &= (p.nobs >= 180) & (ok.sum(0) >= 30)

        def avg(v):
            return np.where(m, v[..., start:stop], 0.0).sum(
                -1, dtype=float
            ) / np.maximum(1, n)

        obs = avg(p.yday)
        for name, values in pred.items():
            s = collapse(
                statistics(avg(values)[..., None], obs[..., None], ok[..., None])
            )
            rows.append(
                dict(
                    region=p.case.name,
                    year=p.year,
                    model=name,
                    start=start + 1,
                    stop=stop,
                    **{k: v.item() for k, v in s.items()},
                )
            )
    return rows


def main():
    from freeze import require_seal

    require_seal()
    results = []
    weeks = []
    for group in ("original", "additional"):
        years = [Panel(Case(group, y)) for y in YEARS]
        results.extend(shuffle(years))
        for p in years:
            weeks.extend(weekly(p))
        print("date and week", group, flush=True)
    save_table(pd.DataFrame(results), "year_reassignment")
    frame = pd.DataFrame(weeks)
    save_table(frame, "weekly_years", VERIFY)
    s = (
        frame.groupby(["region", "start", "stop", "model"])[["rmse", "bias", "mae"]]
        .mean()
        .reset_index()
    )
    save_table(s, "weekly")


if __name__ == "__main__":
    main()
