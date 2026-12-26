"""GPT3 1-degree climatology with two zenith wet delay formulae.

Inputs are decimal degrees, ellipsoidal metres and fractional UTC MJD. GPT3
uses annual and semiannual harmonics (it=0). Both estimates use climatological
water vapour pressure. The Saastamoinen variant uses GPT3 surface temperature,
while Askne–Nordius uses its weighted mean temperature and vapour lapse factor.

References:
    Landskron & Böhm (2018), doi:10.1007/s00190-017-1066-2
    Askne & Nordius (1987), eq. 22, doi:10.1029/RS022i003p00379
    Saastamoinen wet term at zenith, RTKLIB rtklib_2.4.3/src/rtkcmn.c:3714
    TU Wien, https://vmf.geo.tuwien.ac.at/codes/ (gpt3_1.m and asknewet.m)
"""

from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import numpy as np


DEFAULT_GRID = (Path(__file__).resolve().parents[3] / "artifacts/ground_field_v2"
                / "field_learning/empirical_20261227/gpt3/gpt3_1.grd")
GRID_URL = "https://vmf.geo.tuwien.ac.at/codes/gpt3_1.grd"
GRID_SHA256 = "a0a3307ede882b8794ca429ace019e90a04dd61aa7378c67379ffc2aaf05c439"
G = 9.80665
RD = 8.3143 / 0.028965
K2_PRIME = 64.79 - 77.604 * 18.0152 / 28.9644


def _verified(raw):
    if sha256(raw).hexdigest() != GRID_SHA256:
        raise ValueError("Unexpected TU Wien GPT3 1-degree grid SHA-256")
    return raw


def ensure_grid(path=DEFAULT_GRID):
    """Download only by explicit call. Refuse to overwrite an existing grid."""
    path = Path(path)
    if path.exists():
        _verified(path.read_bytes())
    else:
        with urlopen(GRID_URL, timeout=90) as response:
            raw = _verified(response.read())
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as out:
            out.write(raw)
    return path


@lru_cache(maxsize=1)
def _grid(path, mtime_ns, size):
    source = BytesIO(_verified(path.read_bytes()))
    # Pressure, temperature, humidity, lapse, undulation, grid height, lambda, Tm.
    data = np.loadtxt(source, skiprows=1, usecols=(*range(2, 24), *range(34, 44)))
    if data.shape != (180 * 360, 32) or not np.isfinite(data).all():
        raise ValueError("Invalid GPT3 coefficients")
    data[:, 10:20] *= 0.001   # g/kg to kg/kg and K/km to K/m
    data.setflags(write=False)
    return data


def _season(mjd):
    day = np.floor(mjd)
    date = np.datetime64("1858-11-17") + day.astype("timedelta64[D]")
    year_start = date.astype("datetime64[Y]").astype("datetime64[D]")
    doy = (date - year_start).astype(np.float64) + 1.0 + (mjd - day)
    phase = doy * (2 * np.pi / 365.25)
    return np.column_stack((np.ones_like(phase), np.cos(phase), np.sin(phase),
                            np.cos(2 * phase), np.sin(2 * phase)))


def askne_mm(e_hpa, tm_k, lapse):
    """Askne–Nordius wet delay in mm using TU Wien asknewet constants."""
    return 1e-3 * (K2_PRIME + 377600.0 / np.asarray(tm_k)) * RD * (
        np.asarray(e_hpa) / (G * (np.asarray(lapse) + 1.0))
    )


def saastamoinen_mm(e_hpa, t_k):
    """Zenith wet term only, with water vapour pressure in hPa."""
    return 2.277 * (1255.0 / np.asarray(t_k) + 0.05) * np.asarray(e_hpa)


def _at_nodes(data, idx, h, harmonics):
    # Reduce each surrounding node to the target height before interpolating.
    coeff = data[idx]
    dh = h - coeff[:, 20] - coeff[:, 21]
    p0, t0, q, dt = np.einsum("ijk,ik->ji", coeff[:, :20].reshape(-1, 4, 5), harmonics)
    lapse, tm = np.einsum("ijk,ik->ji", coeff[:, 22:].reshape(-1, 2, 5), harmonics)
    press_ratio = np.exp(-G * dh / (RD * t0 * (1.0 + 0.6077 * q)))
    e0 = q * p0 / ((0.622 + 0.378 * q) * 100.0)
    return np.stack((t0 + dt * dh, e0 * press_ratio ** (lapse + 1.0), tm, lapse))


def _met(data, lat, lon, h, mjd):
    # Node centres are at colatitudes and longitudes 0.5, 1.5, ...
    y = 89.5 - lat
    x = lon % 360.0 - 0.5
    polar = (y <= 0) | (y >= 179)
    y = np.clip(y, 0, 179)
    x = np.where(polar, np.floor(x + 0.5), x)
    row = np.floor(y).astype(int)
    col = np.floor(x).astype(int)
    dy, dx = y - row, x - col
    out = np.zeros((4, lat.size))
    harmonics = _season(mjd)
    for r, wy in ((row, 1 - dy), (np.minimum(row + 1, 179), dy)):
        for c, wx in ((col, 1 - dx), (col + 1, dx)):
            out += (wx * wy) * _at_nodes(data, r * 360 + c % 360, h, harmonics)
    return out


def predict(grid_path, lat_deg, lon_deg, h_ell_m, mjd):
    """Broadcast coordinates and times, e.g. S locations and (T, 1) UTC MJDs.

    The path must point to the official verified grid. Use ensure_grid() for
    the initial download. The six returned arrays retain the broadcast shape.
    """
    inputs = np.broadcast_arrays(*[np.asarray(x, dtype=np.float64)
                                   for x in (lat_deg, lon_deg, h_ell_m, mjd)])
    if not all(np.isfinite(v).all() for v in inputs):
        raise ValueError("Non-finite GPT3 inputs")
    if np.any(np.abs(inputs[0]) > 90) or np.any((inputs[1] < -180) | (inputs[1] > 360)):
        raise ValueError("Expected latitude and longitude in decimal degrees")
    path = Path(grid_path).resolve()
    stat = path.stat()
    data = _grid(path, stat.st_mtime_ns, stat.st_size)
    out = np.empty((4, inputs[0].size), dtype=np.float64)
    for start in range(0, out.shape[1], 32768):
        batch = slice(start, start + 32768)
        out[:, batch] = _met(data, *(v.flat[batch] for v in inputs))
    t, e, tm, lapse = out.reshape((4,) + inputs[0].shape)
    return dict(t_k=t, e_hpa=e, tm_k=tm, gpt3_mm=askne_mm(e, tm, lapse),
                saas_mm=saastamoinen_mm(e, t), **{"lambda": lapse})


if __name__ == "__main__":
    print(ensure_grid())
