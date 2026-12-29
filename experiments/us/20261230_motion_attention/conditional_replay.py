"""Resample the exclusive reports conditional on shared values, not on the true sign."""

import argparse
from dataclasses import replace
import json

import numpy as np
from scipy.linalg import cholesky, cho_solve

from panel_motion import CACHE, check_panel, retrieve
from world import (
    HERE,
    LAYOUTS,
    MEAN,
    VELOCITY,
    blocks,
    conditional,
    layout,
    sha,
    write_json,
)

NAME = "innovation"


def parameters(c, kept, extra):
    """Conditional mean operator and independent residual factor in report coordinates."""
    cc = c[np.ix_(kept, kept)]
    cx = c[np.ix_(kept, extra)]
    xx = c[np.ix_(extra, extra)]
    w = cho_solve((cholesky(cc, lower=True), True), cx)
    root = cholesky(xx - cx.T @ w, lower=True)
    np.testing.assert_allclose(cc @ w, cx, atol=1.0e-9, rtol=0)
    np.testing.assert_allclose(w.T @ cc @ w + root @ root.T, xx, atol=1.0e-9, rtol=0)
    return w, root


def redraw(template, geo, common):
    # common is finite on the intersection only. The unique reports and hidden
    # sign of the original experiment are not arguments of this function.
    a, b = [layout(template, geo, mask) for mask in ("block", "spread")]
    both = a.mask & b.mask
    extra = a.mask ^ b.mask
    assert both.sum() == 100 and extra.sum() == 64
    common_grid = replace(a, mask=both)
    y = common[:, both].astype(float) - MEAN
    p, _, _, m, *_ = conditional(common_grid, common)
    rng = np.random.default_rng([241619, template, LAYOUTS.index(geo)])
    positive = rng.uniform(size=len(y)) < p
    noise = rng.normal(size=(len(y), extra.sum()))
    rows = common.copy()
    idx = np.flatnonzero(extra)
    for sign, sel in ((1, positive), (-1, ~positive)):
        c = blocks(a, sign * VELOCITY, visible=False)[0]
        w, h = parameters(c, np.flatnonzero(both), idx)
        rows.reshape(len(y), -1)[np.ix_(sel, idx)] = (
            MEAN + y[sel] @ w + noise[sel] @ h.T
        )
    obs = []
    means = []
    for g in (a, b):
        z = np.where(g.mask, rows, np.nan)
        np.testing.assert_array_equal(z[:, both], common[:, both])
        obs.append(z)
        means.append(conditional(g, z)[3])
    return np.stack(obs), np.stack(means), m


def build(keys, r):
    obs = np.full_like(r["obs"], np.nan)
    post = np.empty_like(r["post"])
    anchor = np.empty_like(post)
    for i in range(0, len(keys), 2):
        _, template, geo, gap = keys[i]
        assert gap == "block" and keys[i + 1][-1] == "spread"
        x, y = r["obs"][i : i + 2]
        common = np.where(np.isfinite(y), x, np.nan)
        z, t, a = redraw(template, geo, common)
        obs[i : i + 2] = z
        post[i : i + 2] = t
        anchor[i : i + 2] = a
    np.testing.assert_array_equal(np.isfinite(obs), np.isfinite(r["obs"]))
    assert np.isfinite(post).all() and np.isfinite(anchor).all()
    return dict(
        obs=obs, post=post, anchor=anchor, **{k: r[k] for k in ("issue", "xy", "query")}
    )


def load():
    keys, r = retrieve("main")
    check_panel("main", keys, r)
    sources = {
        p: sha(HERE / p)
        for p in (
            "conditional_replay.py",
            "world.py",
            "innovation_design.json",
            "panel_motion.py",
        )
    }
    sources["main"] = sha(CACHE / "main.json")
    marker = CACHE / f"{NAME}.json"
    path = CACHE / f"{NAME}.npz"
    if marker.exists():
        record = json.loads(marker.read_bytes())
        assert record["sources"] == sources and record["sha256"] == sha(path)
        with np.load(path, allow_pickle=False) as f:
            v = dict(f)
    else:
        v = build(keys, r)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f, **v)
        tmp.replace(path)
        write_json(marker, dict(sources=sources, sha256=sha(path)))
    return keys, r, v


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predict", action="store_true")
    args = parser.parse_args()
    keys, data, rep = load()
    print("Conditional replay verified", rep["obs"].shape, flush=True)
    if args.predict:
        from predict_motion import predict

        predict(NAME, rep)
        from innovation_score import score

        score(keys, data, rep)
