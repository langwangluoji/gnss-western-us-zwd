"""In-memory checks of the paired estimates and file contracts."""
from contextlib import nullcontext

import numpy as np
import pytest
import secondary as sec


def test_paired_families():
    rng = np.random.default_rng(42)
    ts = 429528 + np.arange(12) * 8 * 24
    q = np.column_stack([np.arange(5) * .125, np.zeros(5)])
    block = sec.Blocks(ts, q, draws=99)
    mask = np.ones((12, 5, 7), dtype=bool)
    mask[1:4, 2, :3] = False
    macro = sec.Macro(block, mask, 1)
    panel, manual = {}, {}
    for tag in ("gpt3", "feature", "residual"):
        fitted, reference = [], []
        for seed in (17, 42):
            e = np.where(mask, rng.normal(size=(4, *mask.shape)), np.nan)
            fitted.append(sec.member(e, [0, 2, 3], macro))
            # Independent replication of station, layout and horizon averaging.
            time = block.B[:, block.t]
            ss = np.einsum("dt,ltsh->dlsh", time, np.nan_to_num(e[[0, 2, 3]]) ** 2)
            count = np.einsum("dt,tsh->dsh", time, mask)
            weights = (count > 0) * block.station[:, :, None]
            rmse = np.sqrt(ss / np.maximum(count[:, None], 1))
            pooled = (rmse.mean(1) * weights).sum(1) / weights.sum(1)
            reference.append(np.stack([pooled[:, 0], pooled[:, 1:].mean(1)], -1))
        panel[tag], manual[tag] = np.stack(fitted), np.stack(reference)
    out = sec.contrasts(panel).set_index(["endpoint", "name"])
    assert len(out) == 6
    for k, endpoint in enumerate(("now", "future")):
        delta = np.stack([manual[a][:, :, k] - manual[b][:, :, k] for a, b in sec.PAIRS])
        means = delta.mean(1)
        se = means[:, 1:].std(1, ddof=1)
        tmax = np.abs((means[:, 1:] - means[:, :1]) / se[:, None]).max(0)
        width = np.quantile(tmax, .95) * se
        rows = out.loc[endpoint].loc[["feature-gpt3", "residual-gpt3", "residual-feature"]]
        np.testing.assert_allclose(rows[["seed17", "seed42"]], delta[:, :, 0], atol=1e-12)
        np.testing.assert_allclose(rows.estimate, means[:, 0], atol=1e-12)
        np.testing.assert_allclose(rows.sim_lo, means[:, 0] - width, atol=1e-12)
        np.testing.assert_allclose(rows.sim_hi, means[:, 0] + width, atol=1e-12)
    e[1, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="masks"):
        sec.member(e, [0, 2, 3], macro)


@pytest.mark.parametrize("tag", ["gpt3", "feature", "residual"])
def test_receipt_and_axes(monkeypatch, tag):
    seed = 42
    ts = np.array([429528, 429552])
    labels = ["L", "M"]
    e = np.zeros((2, 2, 223, 7))
    data = dict(errors=e, origins=ts, layouts=labels)
    key = "gpt3_42" if tag == "gpt3" else "42"
    rec = dict(arm=tag, seed=seed, steps=26000, dev="errors.npz", lock="lock.json")
    file = (sec.PREVIOUS / "training.json" if tag == "gpt3"
            else sec.HERE / f"training_{tag}.json")
    root = sec.WORK.parent / "gpt3_field" if tag == "gpt3" else sec.WORK
    monkeypatch.setattr(sec, "read", {file: {key: rec}}.__getitem__)
    monkeypatch.setattr(sec, "digest", lambda path: path.name)
    monkeypatch.setattr(sec.np, "load", lambda path, **kw: nullcontext(
        {root / f"{tag}_42/errors.npz": data}[path]))
    assert sec.load_errors(tag, seed, ts, labels)[0] is e
    with pytest.raises(AssertionError):
        sec.load_errors(tag, seed, ts[::-1], labels)
    with pytest.raises(AssertionError):
        sec.load_errors(tag, seed, ts, labels[::-1])
    rec["dev"] = "changed"
    with pytest.raises(ValueError, match="digest"):
        sec.load_errors(tag, seed, ts, labels)
