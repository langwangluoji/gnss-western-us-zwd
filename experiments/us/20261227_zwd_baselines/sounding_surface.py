"""Release-time IGRA surface readings for a post hoc comparison on the published cohort.

Run from the project root with ZWD_FIELD_CACHE pointing at the archived field data.
All per-launch values remain in the private artifact tree. Retain the original
surface flags, moisture precedence, launch clock and nominal-height adjustment.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
FIELD = BASE.parent / "20261225_field_learning"
sys.path.insert(0, str(FIELD))

from domain import H, HIST, ROOT, STORE, WORK, digest, read
from vertical_score import METHODS, observations, predicted
from soundings import archive, raw
from profiles19 import integrate

PRIVATE = WORK / "empirical_20261227" / "sounding"
SURFACE = PRIVATE / "surface.csv"
PERIOD = "2022-25"
STATIONS = H / "sonde_sites.csv"
ARCHIVES = H / "input_igra.csv"
PROFILES = HIST / "soundings/igra_profiles.csv"


def saas_mm(*, t_k, e_hpa):
    """Saastamoinen zenith wet term in mm. No pressure-dependent dry term."""
    t, e = np.broadcast_arrays(np.asarray(t_k, float), np.asarray(e_hpa, float))
    if not (np.isfinite(t + e) & (t > 163.15) & (t < 333.15) & (e >= 0)).all():
        raise ValueError("Check surface temperature (kelvin) and vapour pressure (hPa)")
    return 1000.0 * (0.002277 * (1255.0 / t + 0.05) * e)


def surface(level, H, recorded_z):
    """Input is an IGRA non-wind row decoded by soundings.raw: C, %, C and hPa."""
    kind, p, z, c, rh, dp = level
    if kind != 1 or not (0 < p < 1100 and -110 < c < 60):
        raise ValueError("Invalid launch surface")
    if not abs(recorded_z - H) <= 60 or not (z < -500 or z == recorded_z):
        raise ValueError("Height mismatch")
    use_dp = 0 <= dp < 120
    if not use_dp and not (0 <= rh <= 105):
        raise ValueError("No valid humidity")
    x = c - dp if use_dp else c
    e = 6.112 * np.exp(17.67 * x / (x + 243.5)) * (1.0 if use_dp else rh / 100)
    if not (0 <= e < p):
        raise ValueError("Invalid vapour pressure")
    t = c + 273.15
    # Use the same short signed surface-to-site segment as the profile integral.
    adj = 0.001 * (recorded_z - H) * (22.1 + 373900 / t) * e / t
    return t, e, adj, "dp" if use_dp else "rh"


def cohort():
    manifest = read(FIELD / "layer_sources.json")["sources"]
    for fp in (STATIONS, ARCHIVES, PROFILES, H / "soundings.py", FIELD / "layers.py",
               FIELD.parent / "20261224_sonde19/profiles19.py"):
        if digest(fp) != manifest[fp.relative_to(ROOT).as_posix()]:
            raise ValueError(fp.name)
    # Use the original finite-prediction mask and the same model files.
    entries = read(FIELD / "vertical_predictions.json")
    anchored = [r for r in entries if r["layout"] == "ngl"]
    if len(anchored) != 13:
        raise ValueError("Original fitted roster")
    for m in anchored:
        f = STORE / "vertical" / "issued" / f"ngl_{m['model']}_{m['seed']}.npz"
        if digest(f) != m["data"]:
            raise ValueError(f.name)
    pred, df = predicted(observations(PERIOD, "release"), PERIOD, METHODS)
    meta = pd.read_csv(STATIONS)
    np.testing.assert_allclose(meta.height, meta.H + meta.N, atol=2e-6, rtol=0)
    info = pd.read_csv(PROFILES, parse_dates=["release", "nominal"])
    info = info.loc[info.qc.eq("pass"), [
        "station", "nominal", "release", "surface_z", "surface_p", "height_corr", "minutes"
    ]]
    out = df.merge(info, on=["station", "nominal", "release"], validate="one_to_one")
    out = out.merge(meta[["station", "lat", "lon", "height", "H"]], on="station",
                    validate="many_to_one")
    if len(out) != 39438 or out.station.nunique() != 19:
        raise ValueError("Launch cohort differs from the released cohort")
    pd.testing.assert_frame_equal(df, out[df.columns])
    return out, {k: pred[k][:, :, 0] for k in ("111", "kriging")}


def extract():
    df, _ = cohort()
    files = pd.read_csv(ARCHIVES).set_index("site", verify_integrity=True)
    rows = []
    for st, group in df.groupby("station"):
        if digest(archive(st)) != files.loc[st, "sha256"]:
            raise ValueError(st)
        wanted = {r.nominal: r for r in group.itertuples()}
        # Include the nominal 00 UTC launch of 1 Jan 2026 only when actually
        # released in Dec 2025, as in the original profile integration.
        for ts, off, _, _, a in raw(st, 2022, 2026):
            if ts not in wanted:
                continue
            row = wanted.pop(ts)
            if row.minutes != off or a[0, 1] != row.surface_p:
                raise ValueError("First level mismatch")
            t, e, adj, source = surface(a[0], row.H, row.surface_z)
            # z0 is the original validated launch height, including the documented
            # substitute for missing height. This replay audits the reference only.
            v = integrate(a, row.H, row.lat, row.surface_z)
            if (v["qc"] != "pass" or abs(v["integral"] - row.integral) > 1e-7
                    or abs(adj - row.height_corr) > 1e-9 or v["fallback"] != row.fallback):
                raise ValueError("Reference integration mismatch")
            rows.append(dict(station=st, nominal=ts, t_k=t, e_hpa=e, adj_mm=adj,
                             humidity=source, replay_mm=v["integral"] - row.integral))
        if wanted:
            raise ValueError("Missing launches")
        print(st, len(group), flush=True)
    data = pd.DataFrame(rows).sort_values(["nominal", "station"])
    if len(data) != len(df) or data.duplicated(["station", "nominal"]).any():
        raise ValueError("Non-unique profile match")
    PRIVATE.mkdir(exist_ok=True, parents=True)
    data.to_csv(SURFACE, index=False, lineterminator="\n", float_format="%.15g")
    print("Surface sha256", digest(SURFACE), flush=True)


if __name__ == "__main__":
    extract()
