"""Cases, roles, methods and positions shared between forecasting and verification."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from bank import readgeo
from daily import HERE, LAYOUTS, OUT
from products import FIRST, properties

PRED = OUT / "forecasts"
YEARS = tuple(range(2022, 2026))
RANDOM = 5
SEEDS = (17, 42, 73)
PRIMARY = ("D30", "D90", "D1-30", "D1-90", "D31-90")
BANDS = {
    "D1": (1, 1),
    "D2-7": (2, 7),
    "D1-7": (1, 7),
    "D8-14": (8, 14),
    "D15-30": (15, 30),
    "D30": (30, 30),
    "D31-60": (31, 60),
    "D61-90": (61, 90),
    "D90": (90, 90),
    "D1-30": (1, 30),
    "D1-90": (1, 90),
    "D31-90": (31, 90),
    "D8-90": (8, 90),
    "D8-30": (8, 30),
}
PROB = ("season", "split", "aligned", "innovation")
MAIN = (
    "season",
    "split",
    "persistence",
    "harmonic",
    "anomaly",
    "damped",
    "ridge",
    "ridge_daily",
    "linear",
    "fast_only",
    "slow_only",
    "regional",
    "aligned",
    "aligned_fast",
    "innovation",
    "prior_year",
    "date_matched",
    "analogue",
    "fixed",
    "twelve",
    "tau8",
    "harmonic_fast",
    "daily",
    "radial",
    "static",
    "noland",
    "noclock",
    "local",
    "support",
    "mlp",
    "direct",
    "gru",
    "conditional90",
    "taper2",
    "taper8",
    "distance_only",
    "height_lapse",
    "short_only",
    "s17",
    "s42",
    "s73",
)
BASE = (
    "season",
    "split",
    "persistence",
    "harmonic",
    "anomaly",
    "damped",
    "ridge",
    "ridge_daily",
    "linear",
    "fast_only",
    "slow_only",
    "regional",
    "aligned",
    "aligned_fast",
    "innovation",
    "prior_year",
    "date_matched",
    "analogue",
    "fixed",
    "twelve",
    "daily",
    "radial",
    "local",
    "gru",
)
REGIONS = ("original", "additional", "balloon", "replay", "balloon_cas", "local")


@dataclass(frozen=True)
class Case:
    name: str
    year: int
    key: str = FIRST

    @property
    def product(self):
        return "ngl" if self.name in REGIONS[:3] else "cas"

    @property
    def soundings(self):
        return self.name in ("balloon", "balloon_cas", "local")

    @property
    def path(self):
        return PRED / f"{self.name}_{self.year}_{self.key}"

    @property
    def full(self):
        return self.product == "ngl" and self.year < 2025

    @property
    def methods(self):
        if self.name == "original":
            return MAIN
        return BASE

    def query(self):
        if self.soundings:
            q = pd.read_csv(HERE / "sonde_sites.csv")
            if self.name == "local":
                q = q[q["sample"] == "local"].reset_index(drop=True)
            return readgeo(q, "extra")
        if self.name == "additional":
            return readgeo(properties("transfer"), "extra")
        return readgeo(properties("sealed"), "test")

    def read(self, model):
        return np.load(self.path / f"{model}.npy", mmap_mode="r")

    def info(self):
        with np.load(self.path / "meta.npz") as d:
            return dict(d)


def cases(regions=REGIONS):
    assert set(regions) <= set(REGIONS)
    return [
        Case(group, y, k)
        for group in regions
        for y in (
            YEARS
            if group in REGIONS[:3]
            else ((2019,) if group == "local" else (2021,))
        )
        for k in ((FIRST,) if group in REGIONS[:3] else tuple(LAYOUTS))
    ]
