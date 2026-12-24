"""Diagnostic of finite-height local files. Upper residuals are not independent observations."""

import numpy as np
import pandas as pd
from daily import HERE
from soundings import DIR, LOCAL


def layers(file):
    df = pd.read_csv(file, usecols=[0, 5, 6, 8, 9], parse_dates=[0]).rename(
        columns={"Unnamed: 0": "nominal"}
    )
    e = df.WPS
    T = df.TS
    assert T.dropna().between(150, 355).all() and e.dropna().between(0, 100).all()
    q = df.groupby("nominal", sort=False)
    v = (22.1 * e / T + 373900.0 * e / T**2) * 0.001
    # Preserve nominal surface, include signed adjustment to the reported launch level.
    hv = q.ELV.diff()
    dz = hv.where(q.cumcount() > 1)
    piece = (v + v.shift()) * 0.5 * hv
    result = df[~df.nominal.duplicated()].set_index("nominal")[["ELV", "ZWD"]].copy()
    last = df[~df.nominal.duplicated(keep="last")].set_index("nominal")
    result["top"] = last.ELV
    result["cap"] = last.ZWD
    result["nlevels"] = q.size()
    result["invalid"] = v.isna().groupby(df.nominal).sum()
    result["profile_decrease"] = (dz < 0).groupby(df.nominal).any()
    result["integration"] = piece.groupby(df.nominal).sum()
    use = (result.invalid == 0) & (~result.profile_decrease) & (result.nlevels >= 3)
    result["partial_error"] = (result.integration - result.ZWD).where(use)
    result["closure_error"] = (result.partial_error + result.cap).where(use)
    return result.reset_index()


def main():
    records = []
    for r in pd.read_csv(HERE / "local_input.csv").itertuples():
        p = LOCAL / str(r.year) / (r.station + "_met")
        frame = layers(p).assign(station=r.station)
        assert len(frame) == r.nominal
        records.append(frame)
    a = pd.concat(records, ignore_index=True)
    match = pd.read_csv(
        DIR / "local_profiles.csv",
        parse_dates=["nominal"],
        float_precision="round_trip",
    )
    d = a.merge(
        match[["station", "nominal", "qc", "integral", "ZWD"]],
        on=["station", "nominal"],
        how="left",
        validate="one_to_one",
    )
    np.testing.assert_array_equal(d.ZWD_x, d.ZWD_y)
    d = d.rename(columns={"ZWD_x": "ZWD"}).drop(columns="ZWD_y")
    d["absolute"] = (d.integral - d.ZWD).abs()
    d["gt10"] = d.absolute > 10
    d["missing"] = d.invalid > 0
    d.to_csv(DIR / "truncated.csv", index=False)
    checks = []
    active = d[d.qc == "pass"]
    for k, frame in [
        ("local", d),
        ("paired", active),
        ("paired_no_gap", active[~active.missing]),
        ("paired_gap", active[active.missing]),
    ]:
        p = frame.partial_error.dropna()
        c = frame.closure_error.dropna()
        checks.append(
            dict(
                sample=k,
                n=len(frame),
                top_max=frame.top.max(),
                top_median=frame.top.median(),
                median_residual=frame.cap.median(),
                sum_gap=frame.missing.sum(),
                local_valid=len(p),
                partial_bias=p.mean(),
                partial_abs=p.abs().median(),
                closure_bias=c.mean(),
                closure_abs=c.abs().median(),
                closure_abs95=c.abs().quantile(0.95),
                large=int(frame.gt10.sum()),
                absolute=frame.absolute.median(),
                absolute95=frame.absolute.quantile(0.95),
            )
        )
    results = pd.DataFrame(checks)
    print(results.round(4).to_string(index=False))
    results.to_csv(HERE / "local_closure.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
