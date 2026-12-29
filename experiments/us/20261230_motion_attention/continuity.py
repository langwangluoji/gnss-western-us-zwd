"""Artificial coordinate fixtures for the archived, unmodified GNSS query functions."""

import argparse
import json
import numpy as np
import pandas as pd
import torch
import motion
from world import HERE, OUT, sha, write_json

DEST = HERE / "continuity"
OFFSETS = (0.1, 0.01, 0.001, 0.0001)
N = 96
SOURCES = (
    "continuity_design.json",
    "continuity.py",
    "motion.py",
    "world.py",
    "../20261229_attention_field/real_models.py",
    "real_results/scores.json",
)
NAMES = ("111", "attention", "111_S", "attention_S")


def fixture(k, index):
    rng = np.random.default_rng([761951, k, index])
    radius = {16: 85.0, 64: 185.0}[k]
    r = np.r_[
        np.linspace(10, radius - 4, k - 1), np.linspace(radius + 4, 330, N - k - 1)
    ]
    angles = rng.uniform(0, 2 * np.pi, N - 2)
    phi, psi = rng.uniform(0, 2 * np.pi, 2)
    xy = np.vstack(
        ([radius, 0], [-radius, 0], np.c_[r * np.cos(angles), r * np.sin(angles)])
    )
    x, y = xy[:, 0, None], xy[:, 1, None]
    t = np.arange(-336, 1)
    field = (
        80
        + 13 * np.sin((x - 18 * t) / 90 + phi)
        + 9 * np.cos((x - 18 * t + 0.8 * y) / 72 + psi)
        + 6 * np.sin(y / 60 - t / 12)
    )
    order = np.tile(np.arange(N), (2, 1))
    order[1, :2] = [1, 0]
    g = torch.zeros(2, N, 8)
    g[..., :2] = torch.tensor(xy[order] / 1000, dtype=torch.float32)
    obs = torch.tensor(field[order], dtype=torch.float32)
    q = torch.zeros(2, 1 + 2 * len(OFFSETS), 8)
    q[:, 1::2, 0] = -torch.tensor(OFFSETS) / 1000
    q[:, 2::2, 0] = torch.tensor(OFFSETS) / 1000
    return (
        obs,
        g,
        q,
        torch.ones(2, N, dtype=torch.bool),
        torch.full((2,), 415000 + 24 * index),
    )


def check_support(g, q, k):
    sq = (g[:, None, :, :2] - q[:, :, None, :2]).square().sum(-1)
    source = torch.arange(N).repeat(2, 1)
    source[1, :2] = torch.tensor([1, 0])
    assert torch.equal(g[0, source[1]], g[1])
    for scale in (1.0, 1e6):
        d = scale * sq
        for count in (16, 64):
            mask = torch.zeros_like(d, dtype=torch.bool)
            mask.scatter_(2, d.topk(count, largest=False).indices, True)
            mask[1] = mask[1][:, source[1]]
            assert torch.equal(mask[0, 1:], mask[1, 1:])
            changed = (mask[0, 1::2] ^ mask[0, 2::2]).sum(-1)
            if k == count:
                assert (changed == 2).all() and (mask[0, 0] ^ mask[1, 0]).sum() == 2
                assert mask[0, 1::2, 1].all() and mask[0, 2::2, 0].all()
            else:
                assert not changed.any() and torch.equal(mask[0, 0], mask[1, 0])
    # For message passing, no tie can alter the 16-station source graph.
    dist = (g[0, None, :, :2] - g[0, :, None, :2]).square().sum(-1).sort(1).values
    assert (dist[:, 15:17] < dist[:, 16:18]).all()


def models():
    records = json.loads((HERE / "real_results/scores.json").read_bytes())["receipts"]
    for name in NAMES:
        backbone = name.split("_")[0]
        augmented = name.endswith("_S")
        folder = (
            OUT / "real"
            if augmented
            else OUT.parent
            / "field_learning"
            / ("fit" if backbone == "111" else "attention")
        )
        for seed in (17, 42):
            label = f"{name}_{seed}"
            path = folder / label / "final.pt"
            record = records[label]
            assert record["steps"] == 26000 and record["weights"] == sha(path)
            net = motion.make(backbone, "signed" if augmented else "native", axes=2)
            net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            yield name, seed, net.eval(), record["weights"]


def evaluate(net, k, index):
    args = fixture(k, index)
    check_support(args[1], args[2], k)
    mu, _, (sd, _, _) = net(*args)
    for metric, x in [("mean", 45 * mu.double() + 80), ("scale", sd.double())]:
        assert x.shape == (2, 9, 7) and x.isfinite().all()
        for h in (0, 6):
            y = x[:, :, h].numpy()
            tied = abs(y[0, 0] - y[1, 0])
            control = np.max(abs(y[0, 1:] - y[1, 1:]))
            gap = np.abs(y[:, 1::2] - y[:, 2::2]).mean(0)
            yield dict(
                k=k,
                fixture=index,
                metric=metric,
                h=h,
                tied=tied,
                off_swap=control,
                discrepancy=abs(gap[-1] - tied),
                **dict(zip(("at100m", "at10m", "at1m", "at01m"), gap, strict=True)),
            )


def summarize(frame):
    keys = ["model", "k", "metric", "h"]
    vals = ["tied", "off_swap", "discrepancy", "at100m", "at10m", "at1m", "at01m"]
    g = frame.groupby(keys)
    assert len(frame) == 768 and (g.size() == 24).all()
    assert not frame.duplicated(keys + ["seed", "fixture"]).any()
    assert np.isfinite(frame[vals]).all().all() and (frame[vals] >= 0).all().all()
    if frame.off_swap.max() > 0.001:
        raise ValueError("Off-boundary reordering exceeds 0.001 mm; inspect geometry")
    if frame.query("model=='attention' and k==16").tied.max() > 0.001:
        raise ValueError("Unexpected native Transformer k=16 response")
    return pd.concat(
        [g[vals].median().add_suffix("_median"), g[vals].max().add_suffix("_max")],
        axis=1,
    ).reset_index()


@torch.inference_mode()
def compute():
    torch.set_num_threads(1)
    rows = []
    hashes = {}
    for name, seed, net, digest in models():
        print(name, seed, flush=True)
        hashes[f"{name}_{seed}"] = digest
        for k in (16, 64):
            for i in range(12):
                for row in evaluate(net, k, i):
                    rows.append(dict(model=name, seed=seed) | row)
    u = pd.DataFrame(rows)
    return u, summarize(u), hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Public aggregates only")
    parser.add_argument(
        "--replay", action="store_true", help="Repeat with local weights"
    )
    args = parser.parse_args()
    manifest = DEST / "manifest.json"
    src = {s: sha(HERE / s) for s in SOURCES}
    src["core"] = motion.core_sha256
    if manifest.exists() or args.verify or args.replay:
        info = json.loads(manifest.read_bytes())
        assert src == info["sources"]
        assert all(sha(DEST / f) == z for f, z in info["tables"].items())
        records = json.loads((HERE / "real_results/scores.json").read_bytes())[
            "receipts"
        ]
        assert info["weights"] == {
            f"{n}_{s}": records[f"{n}_{s}"]["weights"] for n in NAMES for s in (17, 42)
        }
        u, t = [pd.read_csv(DEST / f) for f in ("units.csv", "summary.csv")]
        pd.testing.assert_frame_equal(
            summarize(u), t, check_dtype=False, check_exact=False, atol=1e-10
        )
        if args.replay:
            copy, _, hashes = compute()
            assert hashes == info["weights"]
            pd.testing.assert_frame_equal(
                copy, u, check_dtype=False, check_exact=False, atol=1e-9
            )
    else:
        u, t, hashes = compute()
        DEST.mkdir(exist_ok=True)
        tables = {}
        for f, df in [("units.csv", u), ("summary.csv", t)]:
            df.to_csv(DEST / f, index=False, float_format="%.17g", lineterminator="\n")
            tables[f] = sha(DEST / f)
        write_json(
            manifest,
            dict(
                sources=src,
                weights=hashes,
                tables=tables,
                torch=str(torch.__version__),
                scope="Analytic smooth artificial fixtures and frozen model functions only. Not a frequency or accuracy estimate on GNSS.",
            ),
        )
    print(
        t.query("metric=='mean'")[
            [
                "model",
                "k",
                "h",
                "tied_median",
                "tied_max",
                "off_swap_max",
                "discrepancy_max",
                "at100m_median",
                "at01m_median",
            ]
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
