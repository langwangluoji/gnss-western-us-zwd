"""Support-matched hindcast scoring, independent of training and neural libraries."""

import json
from functools import cached_property

import numpy as np
import pandas as pd
from compare import windows
from daily import HERE, OUT, T0, timeidx
from products import destinations
from spec import BANDS, Case, cases
from state import calendar

VERIFY = OUT / "verification"
TABLES = HERE / "evidence"
ENDPOINTS = tuple(BANDS)
LEADS = tuple("D" + str(i + 1) for i in range(90))
METRICS = ("n", "rmse", "bias", "mae", "mse", "target")
PUBLIC = (
    "season",
    "split",
    "persistence",
    "fast_only",
    "slow_only",
    "aligned",
    "innovation",
    "ridge",
    "ridge_daily",
    "linear",
    "prior_year",
    "ngl_split",
    "terrain",
    "terrain_fast",
    "fixed_mix",
    "free",
    "tree",
    "attention",
    "gru",
)
SAMPLES = ("pair", "single", "nominal_pair", "strict", "known")


def all_cases():
    return cases() + [Case("original", 2026), Case("additional", 2026)]


def support_year(year):
    if year == 2026:
        return timeidx("2026-12-01") - timeidx("2026-01-01")
    return len(calendar(year, True))


def band_reduce(x, valid):
    """Return issue-by-site band sums. The mask is solely determined by observations."""
    assert x.shape == valid.shape and valid.shape[-1] == 90
    # Use float64 for differences and long accumulations.
    pref = np.cumsum(np.where(valid, x, 0.0), -1, dtype="f8")
    return np.stack(
        [
            pref[..., b - 1] - (pref[..., a - 2] if a > 1 else 0.0)
            for a, b in BANDS.values()
        ],
        -1,
    )


def averages(x, valid, count):
    return band_reduce(x, valid) / np.maximum(1, count)


def eligibility(obs, nobs, sonde=False, restriction="standard", daily=False):
    """Station-year inclusion and minimum number of forecasts per station and endpoint."""
    assert restriction in ("standard", "any", "complete")
    if restriction == "any":
        min_obs, min_issues = 1, 1
    elif sonde:
        min_obs, min_issues = 60, 10
    else:
        min_obs, min_issues = 180, 30
    valid = np.isfinite(obs)
    if not daily:
        count = band_reduce(valid, valid).astype("i2")
        lengths = np.array([b - a + 1 for a, b in BANDS.values()])
        cutoff = 1 if restriction == "complete" else 0.8
        mask = count >= (lengths * cutoff)
    else:
        mask = valid.copy()
    eligible = (nobs[:, None] >= min_obs) & (mask.sum(axis=0) >= min_issues)
    return mask & eligible[None]


def statistics(p, y, keep):
    assert p.shape == y.shape == keep.shape
    assert np.isfinite(p[keep]).all() and np.isfinite(y[keep]).all()
    n = keep.sum(axis=0)
    e = np.where(keep, p.astype("f8") - y, 0.0)

    def avg(x):
        v = x.sum(axis=0, dtype="f8") / np.maximum(n, 1)
        return np.where(n > 0, v, np.nan)

    mse = avg(e**2)
    return np.stack(
        [n, np.sqrt(mse), avg(e), avg(np.abs(e)), mse, avg(np.where(keep, y, 0.0))],
        axis=-1,
    )


def collapse(st):
    """Reduce station metrics with equal station weights. Provide pooled scores separately."""
    n = st[..., 0]
    present = (n > 0).sum(axis=0)
    records = n.sum(axis=0)
    result = dict(sites=present, records=records.astype("i8"))
    for j, name in enumerate(METRICS[1:], start=1):
        value = np.nansum(st[..., j], axis=0) / np.maximum(present, 1)
        result[name] = np.where(present, value, np.nan)
        pooled = np.nansum(st[..., j] * n, axis=0) / np.maximum(records, 1)
        if name == "mse":
            result["pooled_rmse"] = np.where(records, np.sqrt(pooled), np.nan)
        if name in ("bias", "mae"):
            result["pooled_" + name] = np.where(records, pooled, np.nan)
    return result


def observed(case, sample="pair"):
    from freeze import require_seal

    require_seal()
    info = case.info()
    origins = info["origins"]
    n = len(origins) + 90
    dates = pd.date_range(f"{case.year}-01-01", periods=n)
    if case.soundings:
        base = OUT / "soundings"
        if sample == "provided":
            assert case.name == "local"
            d = pd.read_csv(base / "local_nominal.csv", parse_dates=["date"]).rename(
                columns={"mean": "z"}
            )
        else:
            assert sample in SAMPLES
            src = "local" if case.name == "local" else "igra"
            d = pd.read_csv(base / (src + "_daily.csv"), parse_dates=["date"])
            d = d[d["case"] == sample]
        obs = d.pivot(index="date", columns="station", values="z").reindex(
            index=dates, columns=info["names"]
        )
        return obs.to_numpy(dtype="f8")
    if case.year == 2026:
        from recent2026 import file, TARGETS

        path = file(TARGETS[case.name])
    else:
        path = destinations(
            {"original": "sealed", "additional": "transfer", "replay": "cas_test"}[
                case.name
            ]
        )[0]
    with np.load(path) as d:
        assert np.array_equal(info["names"], d["names"])
        start = int(origins[0] - d["start"])
        x = d["z"][start : start + n]
        assert x.shape == (n, len(info["names"])) and start >= 0
    return x.astype("f8")


class Panel:
    def __init__(self, case, sample="pair", length="main", synthetic=None):
        self.case = case
        self.year = case.year
        self.sample = sample
        self.length = length
        if synthetic is None:
            self.f = case.info()
            self.manifest = json.loads((case.path / "manifest.json").read_bytes())
            obs = observed(case, sample)
        else:
            self.f, self.manifest, obs = synthetic
        self.names = self.f["names"]
        self.year_days = support_year(case.year)
        if length == "main":
            n = self.year_days - 90
        elif length == "nov":
            self.year_days = timeidx(f"{case.year}-12-01") - timeidx(
                f"{case.year}-01-01"
            )
            n = self.year_days - 90
        elif length == "full":
            assert case.full or (synthetic is not None and case.year == 2025)
            n = self.year_days
        else:
            raise ValueError(length)
        self.n = n
        self.m = len(self.names)
        self.o = self.f["origins"][:n]
        self.dates = pd.DatetimeIndex(T0 + pd.to_timedelta(self.o, unit="d"))
        assert np.array_equal(self.o, np.arange(self.o[0], self.o[0] + n))
        assert self.o[0] == timeidx(f"{case.year}-01-01")
        self.y = obs[: n + 90]
        assert self.y.shape == (n + 90, self.m)
        self.nobs = np.isfinite(self.y[: self.year_days]).sum(0)
        self.out = VERIFY / case.path.name / (sample + "_" + length)
        self.keys = dict(
            region=case.name,
            year=self.year,
            layout=case.key,
            sample=sample,
            period=length,
        )

    @property
    def yday(self):
        return windows(self.y)

    @cached_property
    def valid(self):
        return np.isfinite(self.yday)

    @cached_property
    def count(self):
        return band_reduce(self.valid, self.valid).astype("i2")

    @cached_property
    def yband(self):
        return averages(self.yday, self.valid, self.count)

    @property
    def scale(self):
        return self.f["scale"][: self.n + 90]

    def keep(self, daily=False, mode="standard"):
        cache = self.__dict__.setdefault("_masks", {})
        if (daily, mode) not in cache:
            cache[daily, mode] = eligibility(
                self.yday, self.nobs, self.case.soundings, mode, daily
            )
        return cache[daily, mode]

    @cached_property
    def replicas(self):
        if (
            self.case.name not in ("original", "additional", "balloon")
            or self.year == 2026
        ):
            return {}
        out = {}
        for folder in ("replica", "competitors", "refined"):
            info = json.loads((HERE / (folder + "_archive.json")).read_bytes())
            for i in info["files"]:
                if i["case"] == self.case.path.name:
                    out[i["name"]] = folder
        return out

    @property
    def methods(self):
        names = self.manifest["variants"] + list(self.replicas)
        if (
            self.length != "full"
            and self.case.name in ("original", "additional")
            and self.year < 2026
        ):
            names = names + ["hold_hour", "hold_krige"]
        return names

    def pred(self, name):
        if name in self.manifest["variants"]:
            v = self.case.read(name)[: self.n]
        elif name in self.replicas:
            path = OUT / self.replicas[name] / self.case.path.name / (name + ".npy")
            v = np.load(path, mmap_mode="r")[: self.n]
        elif name in ("hold_hour", "hold_krige"):
            tag = "sealed" if self.case.name == "original" else "transfer"
            frames = []
            for k in ["krige"] if name == "hold_krige" else [17, 42]:
                with np.load(OUT / "hourly" / f"{tag}_{k}.npz") as h:
                    times = (
                        self.o * 24
                        + int(np.datetime64("2000-01-01", "h").astype(int))
                        + 23
                    )
                    i = pd.Index(h["origins"]).get_indexer(times)
                    assert (i >= 0).all() and np.array_equal(h["names"], self.names)
                    frames.append(h["p"][i] if k == "krige" else h["p"][i, :, 0])
            v = np.broadcast_to(np.mean(frames, axis=0)[..., None], self.yday.shape)
            assert np.isfinite(v).all()
        else:
            raise KeyError(name)
        assert v.shape == self.yday.shape
        return v

    def band(self, p):
        return averages(p, self.valid, self.count)

    def error(self, method, daily=False, mode="standard"):
        value = self.pred(method)
        e = value - self.yday if daily else self.band(value) - self.yband
        return np.where(self.keep(daily, mode), e, np.nan)


def save_table(d, name, root=TABLES):
    root.mkdir(exist_ok=True, parents=True)
    path = root / (name + ".csv")
    tmp = path.with_suffix(".tmp")
    d.to_csv(tmp, index=False, float_format="%.8f")
    tmp.replace(path)
    return path


def rowframe(panel, name, st, daily, mode):
    keys = LEADS if daily else ENDPOINTS
    return pd.DataFrame(
        dict(**panel.keys, model=name, mode=mode, endpoint=keys, **collapse(st))
    )


def target_set(panel, mode):
    if panel.length != "main" or (
        panel.case.soundings and panel.sample not in ("provided", "pair")
    ):
        return [i for i in panel.methods if i in PUBLIC]
    if mode == "standard":
        return panel.methods
    return [i for i in panel.methods if i in PUBLIC]


def verify(panel):
    panel.out.mkdir(exist_ok=True, parents=True)
    endpoint = []
    daily = []
    keep_d = panel.keep(True)
    modes = ["standard"] if panel.length != "main" else ["standard", "complete", "any"]
    keep = {k: panel.keep(False, k) for k in modes}
    methods = target_set(panel, "standard")
    stored = []
    daily_stored = []
    dm = []
    for name in methods:
        p = panel.pred(name)
        if name in PUBLIC:
            s = statistics(p, panel.yday, keep_d)
            daily.append(rowframe(panel, name, s, True, "standard"))
            daily_stored.append(s)
            dm.append(name)
        b = panel.band(p)
        for mode, mask in keep.items():
            if name not in target_set(panel, mode):
                continue
            st = statistics(b, panel.yband, mask)
            endpoint.append(rowframe(panel, name, st, False, mode))
            if mode == "standard":
                stored.append(st)
    np.savez(
        panel.out / "scores.npz",
        endpoint=np.stack(stored),
        methods=np.asarray(methods),
        daily=np.stack(daily_stored),
        daily_names=np.asarray(dm),
        station=panel.names,
        nobs=panel.nobs,
        totals=panel.count.sum((0, 1)),
    )
    return pd.concat(endpoint, ignore_index=True), pd.concat(daily, ignore_index=True)


def archive(panel, field, daily=False):
    with np.load(panel.out / "scores.npz") as z:
        assert np.array_equal(panel.names, z["station"])
        m = z["daily_names" if daily else "methods"].tolist()
        a = z["daily" if daily else "endpoint"][:, :, :, METRICS.index(field)]
    return dict(zip(m, a))


def selections(case):
    yield "pair", "main"
    if case.full:
        yield "pair", "full"
    if case.name in ("original", "additional") and case.year < 2026:
        yield "pair", "nov"
    if case.soundings:
        for s in list(SAMPLES[1:]) + (["provided"] if case.name == "local" else []):
            yield s, "main"


def reports():
    from freeze import require_seal

    require_seal()
    counts = []
    endpoints = []
    lead = []
    for case in all_cases():
        for sample, length in selections(case):
            p = Panel(case, sample, length)
            key = dict(
                **p.keys,
                origins=p.n,
                days=p.year_days,
                registered=p.m,
                any_sites=int((p.nobs > 0).sum()),
                threshold=60 if case.soundings else 180,
                eligible=int((p.nobs >= (60 if case.soundings else 180)).sum()),
                obs_days=int(p.nobs.sum()),
                usable_refs=len(p.f["refs"]),
                min_active=int(p.f["refcount"][: p.n].min()),
                median_active=float(np.median(p.f["refcount"][: p.n])),
            )
            counts.append(key)
            a, d = verify(p)
            endpoints.append(a)
            lead.append(d)
            if sample == "pair" and length == "main":
                print(case.path.name, key["eligible"], key["obs_days"], flush=True)
    a = pd.concat(endpoints, ignore_index=True)
    d = pd.concat(lead, ignore_index=True)
    save_table(pd.DataFrame(counts), "coverage")
    for table, title in [(a, "windows"), (d, "daily")]:
        save_table(table, title + "_all", VERIFY)
        assert not table.duplicated(
            [
                "region",
                "year",
                "layout",
                "sample",
                "period",
                "mode",
                "model",
                "endpoint",
            ]
        ).any()
        main = table.query(
            "period=='main' and mode=='standard' and sample=='pair' and year<2026"
        )
        short = "daily" if title == "daily" else "windows"
        save_table(main.query("region=='original'"), short + "_original_years")
        cols = ["region", "model", "endpoint"]
        metrics = [
            "rmse",
            "mae",
            "bias",
            "mse",
            "pooled_rmse",
            "pooled_mae",
            "pooled_bias",
        ]
        byyear = main.groupby(cols + ["year"])[metrics].mean().reset_index()
        result = byyear.groupby(cols)[metrics].mean()
        result["years"] = byyear.groupby(cols).rmse.count()
        save_table(result.reset_index(), short + "_summary")
    print("Verification complete", len(a), len(d), flush=True)


if __name__ == "__main__":
    reports()
