"""Synthetic CPU checks for raw marginal scoring and frozen replay."""

import contextlib
import csv
import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch as t

import calibration as cal
import real_models
from test_real_models import inputs


def test_known_gaussian_scores():
    zero = cal.metrics([0], [3])
    assert zero["crps_mm"] == pytest.approx(3 * (np.sqrt(2) - 1) / np.sqrt(np.pi))
    assert zero["nll_nats"] == pytest.approx(np.log(3 * np.sqrt(2 * np.pi)))
    row = cal.metrics([0, -2, 3.6, 4.2], [2, 2, 2, 2])
    assert [row[f"coverage{p}"] for p in (50, 90, 95)] == [0.25, 0.50, 0.75]
    assert row["z_mean"] == pytest.approx(0.725)
    assert row["z_sd"] ** 2 + row["z_mean"] ** 2 == pytest.approx(row["z_rms"] ** 2)
    assert cal.metrics([-1], [1])["crps_mm"] == pytest.approx(0.6024413576276163)


def test_raw_pooling_and_reliability():
    e = np.ones((2, 3, 2, 1, 7))
    e[1] *= 3
    e[..., 1] *= 5
    e[:, :, 1, 0, 1] = np.nan
    s = np.full_like(e, 5)
    s[1] = 20
    rows, bins = cal.summarize("111", e, s)
    assert len(rows) == 24 and len(bins) == 14
    now, future = [
        r for r in rows if r["seed"] == "both" and r["period"] in ("now", "future")
    ]
    assert (now["cases"], now["records"], future["cases"], future["records"]) == (
        2,
        12,
        11,
        66,
    )
    assert now["rmse_mm"] == pytest.approx(np.sqrt(5))
    assert future["rmse_mm"] == pytest.approx(np.sqrt((25 + 10) * 5 / 11))
    assert now["sigma_rms_mm"] == pytest.approx(np.sqrt((25 + 400) / 2))
    assert now["sigma_mean_mm"] == 12.5
    assert [r["records"] for r in bins if r["period"] == "now"] == [0, 6, 0, 0, 0, 0, 6]
    for target in (now, future):
        cells = [r for r in bins if r["period"] == target["period"] and r["records"]]
        assert sum(r["records"] for r in cells) == target["records"]
        for key in ("crps_mm", "coverage90", "nll_nats", "z_mean"):
            total = sum(r["records"] * r[key] for r in cells)
            assert total / target["records"] == pytest.approx(target[key])
    written = list(csv.DictReader(io.StringIO(cal.csv_bytes(bins).decode())))
    assert written[0]["rmse_mm"] == "" and written[1]["rmse_mm"] == "1.0"
    e[0, 0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="masks"):
        cal.summarize("111", e, s)


def test_replay_rejects_changed_error_mask_or_invalid_scale():
    mean = np.ones(2, dtype="f4")
    truth = np.array([0, np.nan], dtype="f4")
    expected = mean - truth
    cal.check_batch(mean, mean, truth, expected)
    for error in (np.nextafter(expected, 2), np.nan_to_num(expected)):
        with pytest.raises(AssertionError):
            cal.check_batch(mean, mean, truth, error)
    for value in (0, -1, np.inf, np.nan):
        with pytest.raises(ValueError, match="scale"):
            cal.check_batch(mean, np.array([value, 2]), truth, expected)


@t.no_grad()
def test_final_scale_is_in_mm_for_every_architecture():
    t.set_num_threads(2)
    args = inputs()
    for model in cal.MODELS:
        base, _, variant = model.partition("_")
        net = real_models.make(base, variant or "base").eval()
        p, _, params = net(*args)
        s = params[0]
        m, sigma = cal.predict(net, args)
        t.testing.assert_close(m, p * 45 + 80, rtol=0, atol=0)
        t.testing.assert_close(sigma, s, rtol=0, atol=0)
        assert (sigma > 0).all() and sigma.shape == m.shape
        # One observation removes all bivariate terms in the training loss.
        y = t.full_like(p, float("nan"))
        y[0, 0, 0] = p[0, 0, 0] - 1
        score = real_models.core.composite(p, params, y, args[2])
        std = s[0, 0, 0]
        t.testing.assert_close(score, std.log() + 0.5 * (45 / std).square())


def test_full_synthetic_replay_without_archive_or_device(monkeypatch):
    t.set_num_threads(2)
    dates = 429528 + np.arange(180) * 7
    data = t.full((180, 223, 7), float("nan"))
    for lead, n in enumerate(cal.CFG["valid_per_lead"]):
        ix = t.arange(n)
        data[ix // 211, ix % 211, lead] = (ix % 73).float()
    layouts = {str(i): list(range(n)) for i, n in enumerate([91, 182, 363] * 3)}
    archive = dict(
        origins=dates,
        layouts=list(layouts),
        errors=np.broadcast_to((80 - data).numpy(), (9, 180, 223, 7)),
    )
    obs = SimpleNamespace(
        g=t.zeros(182, 8),
        d=t.zeros(223, 8),
        orig=dates,
        hours=dates,
        future=t.arange(7),
        gd=data.transpose(1, 2).reshape(-1, 223),
        gpu=t.as_tensor,
        layouts=list(layouts),
        sp=dict(layouts=layouts, fit=np.arange(182)),
        read_history=lambda pos, ids: t.zeros(len(pos), len(ids), 337),
    )

    class SyntheticNet(t.nn.Module):
        def forward(self, x, g, q, active, h):
            assert x.shape == (6, 182, 337) and q.shape == (6, 223, 8)
            p = t.zeros(6, 223, 7)
            return p, p, (p + 7, None, None)

    r = SimpleNamespace(j=SimpleNamespace(obs=obs), t=t, DEST=Path("synthetic"))
    monkeypatch.setattr(real_models, "make_arm", lambda model: SyntheticNet())
    monkeypatch.setattr(t, "load", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        np, "load", lambda *args, **kwargs: contextlib.nullcontext(archive)
    )
    e, s = cal.evaluate(r, "attention_D", 17)
    np.testing.assert_array_equal(e, archive["errors"][[1, 4, 7]])
    assert (s == 7).all()
    rows, _ = cal.summarize("attention_D", [e, e], [s, s])
    members = {row["period"]: row for row in rows if row["seed"] == "both"}
    assert members["now"]["cases"] == 33214 and members["now"]["records"] == 199284
    assert (
        members["future"]["cases"] == 199152 and members["future"]["records"] == 1194912
    )


def test_archive_requires_paired_fits():
    schedules = {seed: str(seed) for seed in cal.SEEDS}
    starts = {
        f"{b}_{s}": dict(augmented=f"{b}_{s}")
        for b in ("111", "attention")
        for s in cal.SEEDS
    }
    lock = dict(
        seeds=cal.SEEDS,
        steps=26000,
        schedules={str(k): v for k, v in schedules.items()},
        starts=starts,
        sources={
            "replay": "replay.json",
            "core": "core",
            "real_models.py": "real_models.py",
            "score_design.json": "score_design.json",
        },
    )

    def validate(path, steps, digest):
        model, seed = path.name.rsplit("_", 1)
        return dict(
            arm=model,
            seed=int(seed),
            initial=f"{model.split('_')[0]}_{seed}",
            schedule=seed,
            lock=digest,
            weights="weights",
            dev="dev",
        )

    r = SimpleNamespace(
        DEST=Path("synthetic"),
        N=26000,
        SEEDS=cal.SEEDS,
        REPLAY=Path("replay.json"),
        core_sha256="core",
        verify_replay=lambda: schedules,
        validate_archive=validate,
        sha=lambda p: p.name,
        read=lambda p: lock if p.name == "lock.json" else cal.CFG,
        original=lambda model, seed: Path("original") / f"{model}_{seed}",
    )
    assert len(cal.sources(r)["runs"]) == 12
    lock["starts"]["111_42"]["augmented"] = "changed"
    with pytest.raises(AssertionError):
        cal.sources(r)
