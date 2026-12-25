"""Select an illustrative pair from the already examined 2019 balloon profiles.

The additional screen on the measured total is intentional. This is a
retrospective illustration of vertical ambiguity, separate from the matched
prediction scores. No input from these profiles participates in any fit.
"""

import numpy as np
import pandas as pd

from domain import HERE, digest, dump
from vertical_score import observations, predicted
from layer_pairs import match, floor_error
from layers import LOCAL, archive, checked, masks2019, layer_data, wet, gravity


def choose(frame, surface, tolerance=2.0):
    """Apply the second filter after the original disjoint pairing."""
    i, j, _, st = match(frame, surface, tolerance)
    total = frame.integral.to_numpy()
    layer = frame.igra500.to_numpy()
    mask = np.abs(total[i] - total[j]) <= tolerance
    if not mask.any():
        raise ValueError("No matched profiles")
    x = (total[j] - total[i])[mask]
    y = (layer[j] - layer[i])[mask]
    gaps = np.abs(y)
    # Use a stable nearest-to-median choice, with no prediction error criterion.
    k = np.argmin(abs(gaps - np.median(gaps)))
    err = floor_error(x, y)
    assert np.isfinite(err).all() and err.min() >= 0
    report = dict(
        resolved=len(frame),
        paired=len(i),
        both=int(mask.sum()),
        sites=len(np.unique(st[mask])),
        median_layer_gap_mm=float(np.median(gaps)),
        quartiles_mm=np.quantile(gaps, [0.25, 0.75]).tolist(),
        larger_than_column_gap=int((gaps > np.abs(x)).sum()),
        outside_feasible_interval=int((err > 0).sum()),
        rms_lower_bound_mm=float(np.sqrt(np.mean(err**2))),
        selected_gap_mm=float(gaps[k]),
    )
    return [int(i[mask][k]), int(j[mask][k])], report, (x, y)


def example():
    estimates, data = predicted(observations("2019", "nominal"), "2019", ["continued"])
    use = (data.gap500 <= 500) & (data.localgap500 <= 500)
    frame = data[use].reset_index(drop=True)
    surface = estimates["continued"].mean(0)[use, 0]
    ids, report, diff = choose(frame, surface)
    items = frame.loc[ids].sort_values("nominal")
    st = items.station.unique().item()
    sites, selected = masks2019()
    loc = sites.set_index("site").loc[st]
    rows = selected[selected.site == st].set_index("time")
    example_times = set(pd.to_datetime(items.nominal))
    source = checked(LOCAL / "noaa" / f"{st}.txt")
    curves = []
    for ts, _, a in archive.parse(source):
        if ts not in example_times:
            continue
        rec = rows.loc[ts]
        paper = items.loc[pd.to_datetime(items.nominal) == ts].iloc[0]
        p, t, e, _ = layer_data(a, loc.lat)
        virtual = t / (1 - 0.378 * e / p)
        dz = 287.05 * (virtual[1:] + virtual[:-1]) * np.log(p[:-1] / p[1:])
        dz /= 2 * gravity(loc.lat)
        z = rec.surface_z - loc.H + np.r_[0, np.cumsum(dz)]
        # Reinsert the 500 m cut in the polyline and integrate both parts.
        cut = np.searchsorted(z, 500.0)
        rate = wet(t, e)
        value = np.interp(500.0, z, rate)
        z = np.insert(z, cut, 500.0)
        rate = np.insert(rate, cut, value)
        corrected = z[0] * rate[0]
        delta = np.diff(z) * (rate[1:] + rate[:-1]) * 0.5
        upper = np.r_[np.cumsum(delta[::-1])[::-1], 0.0]
        np.testing.assert_allclose(
            [upper[0] + corrected, delta[:cut].sum() + corrected, upper[cut]],
            [paper.integral, paper.igra500, paper.integral - paper.igra500],
            atol=1e-6,
            rtol=0,
        )
        curves.append((ts, z, rate, upper))
    assert len(curves) == 2
    report.update(
        station=st,
        times=[r[0].isoformat() for r in curves],
        source_sha256=digest(source),
        code_sha256=digest(HERE / "profile_example.py"),
        timing="Descriptive follow-up after inspecting the 2019 profiles.",
        selection=(
            "Require local and IGRA layers resolved at 500 m. Match as in "
            "layer_pairs.py within 2 mm. Require absolute IGRA column difference "
            "at most 2 mm too, then choose the nearest to the median absolute "
            "IGRA 500 m layer difference, without using the network layer error."
        ),
    )
    return report, curves, diff, items


if __name__ == "__main__":
    report, _, _, _ = example()
    dump(HERE / "profile_example.json", report)
    print(report)
