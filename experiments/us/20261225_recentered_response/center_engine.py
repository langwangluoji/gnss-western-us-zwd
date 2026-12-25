"""Reference-only seasonal recentering of previously fitted short and long responses."""

from functools import lru_cache
import numpy as np
import torch
import time

from center_frame import (
    U,
    H,
    X,
    F,
    C,
    STORE,
    REGIONS,
    PERIOD,
    digest,
    read,
    load,
    table,
    origins,
    timeidx,
    frame,
    query,
)
from center_memory import library, first_moments, smooth, verify_zero
from crossfit import version, fold_ids, year_size
from recent_series import stream
from observations import references
from casework import prepare
from neural import features, NCOL, load_net
from learn_data import local
from responses import edge_tensors
from second_paths import norm_preds
from make_issues import local_models
from fit_responses import configure
from forecast import Model
from compare import windows


@lru_cache(1)
def fingerprint():
    # Do not change the cached version used to verify the parent histories.
    z = dict(version())
    for k in (
        "center_frame.py",
        "design.json",
        "estimation.json",
        "center_memory.py",
        "center_engine.py",
        "geometry.csv",
        "sample.json",
        "sites.csv",
    ):
        z["center_" + k] = digest(U / k)
    for k in ("reference_inputs.json", "recent_series.py", "historical.csv"):
        z["prev_" + k] = digest(F / k)
    return z


def year_orig(y):
    if y in PERIOD:
        return origins(y)
    assert y in (2017, 2018)
    c = timeidx(f"{y}-01-01")
    return np.arange(c, c + year_size(y) - 90)


def whole(reg, y):
    assert y < 2026 and 2017 <= y
    r, z, h = references(reg, f"{y+1}-01-01")
    assert len(z) == year_orig(y)[-1] + 91
    return r, z, h


def net(reg, y, mode="new", idx=None, fold=None):
    o = year_orig(y)
    c = o[0]
    if idx is not None:
        o = o[idx : idx + 1]
    end = int(o[-1]) + 1
    if y < 2026:
        r, z, h = whole(reg, y)
        z, h = z[:end], h[:end]
    else:
        r, z, h = stream(reg, end)
    if mode == "train":
        assert y <= 2025 and fold in (0, 1, 2, 3)
        ok = fold_ids(reg, r) != fold
        q = r[~ok].reset_index(drop=True)
        r = r[ok].reset_index(drop=True)
        z, h = z[:, ok], h[:, ok]
    else:
        assert mode in ("old", "new")
        q = frame(reg, "target") if mode == "old" else query(reg)
    assert not set(r.station) & set(q.station) and not set(q.physical_group) & set(
        r.physical_group
    )
    assert len(z) == len(h) == end
    return z, h, r, q, o, c


class Engine:
    def __init__(self, device="cuda"):
        assert device in ("cpu", "cuda")
        configure(42)
        self.device = device
        self.previous = Model()
        self.short = local_models(device)
        self.long = [
            load_net(f"gru_48_{seed}_10000", self.previous.stats).to(device)
            for seed in (17, 42)
        ]

    @torch.inference_mode()
    def apply(self, f, graph):
        assert not {"obs", "labels", "y", "truth"} & set(f)
        x = features(f)
        g = edge_tensors(graph, self.device)
        result = norm_preds("near_location", self.short, x, g)
        v = torch.from_numpy(x.reshape(-1, NCOL))
        preds = []
        for model in self.long:
            y = (
                torch.cat([model(z.to(self.device)) for z in v.split(8192)])
                .cpu()
                .numpy()
            )
            preds.append(y.reshape(*x.shape[:2], 90))
        return dict(
            L=np.mean(result, axis=0, dtype=np.float32),
            G=np.mean(preds, axis=0, dtype=np.float32),
        )

    def average(self, z, h, r, q, cut, o):
        # Normalization and the empirical distribution use no current-year row.
        assert len(z) == len(h) == cut and o[0] >= cut
        f, g = library(z, h, r, q, cut)
        assert f["orig"][-1] == cut - 1
        cover = f["aux"][:, :, 1] >= 0.03
        days = f["orig"]
        refs = f["refs"]
        old = self.apply(f, g)
        del f, g
        m, d = smooth(o, *first_moments(days, cover, old))
        check = verify_zero(days, o, cover, old, m)
        return (
            m,
            dict(
                min_den=float(d.min()),
                min_dates=int(cover.sum(0).min()),
                zero_error=check,
            ),
            refs,
        )

    def calculate(self, entry):
        z, h, r, q, o, cut = entry
        assert len(z) == len(h) == o[-1] + 1
        m, record, ids = self.average(z[:cut], h[:cut], r, q, cut, o)
        f = prepare(entry)
        assert np.array_equal(f["refs"], ids)
        g = local(f, z, h, r, q)
        current = self.apply(f, g)
        v = transform(f, current, m)
        return v, f, dict(refs=len(ids), days=len(o), n=len(q), **record)


def transform(f, current, means):
    # Recenter standardized responses before restoring units. Clipping is later.
    assert set(current) == set(means) == {"G", "L"}
    H0 = windows(f["mu"])
    S = windows(f["season"])
    sigma = windows(f["scale"])
    u = dict(S=S, H=H0)
    for tag, n in (("L", 7), ("G", 90)):
        level = H0[..., :n]
        c = S[..., :n]
        s = sigma[..., :n]
        x = current[tag]
        m = means[tag]
        assert m.shape == x.shape == level.shape
        u[tag] = level + s * x
        u["offset_" + tag] = c + s * x
        u["center_" + tag] = (c + s * (x - m)).astype("f4")
        u["mean_" + tag] = (level + s * m).astype("f4")
        # Accounting for the applied correction before physical clipping.
        np.testing.assert_allclose(
            u["center_" + tag] - u[tag], c - u["mean_" + tag], atol=0.00015, rtol=1e-6
        )
    return u


def shrink(base, value, a):
    assert 0.0 <= a <= 1.0
    return (base.astype(float) + a * (value.astype(float) - base)).astype("f4")


def alternatives(d, alpha):
    S = d["S"]
    p = {
        k: np.maximum(0.0, d[k])
        for k in ("S", "H", "G", "mean_G", "center_G", "offset_G")
    }
    for k in ("L", "mean_L", "center_L", "offset_L"):
        a = S.copy()
        a[..., :7] = np.maximum(0.0, d[k])
        p[k] = a
    t = S.copy()
    t[..., :7] = np.maximum(0.0, shrink(d["L"], d["center_L"], alpha[0]))
    p["blend_L"] = t.copy()
    for sl, b in [(slice(7, 30), alpha[1]), (slice(30, 90), alpha[2])]:
        t[..., sl] = np.maximum(0.0, shrink(S[..., sl], d["center_G"][..., sl], b))
    p["blend"] = t
    assert all(
        np.array_equal(p[k][..., 7:], S[..., 7:])
        for k in ("L", "mean_L", "offset_L", "center_L", "blend_L")
    )
    assert np.array_equal(p["blend"][..., :7], p["blend_L"][..., :7])
    return p
