"""Post hoc precision of the 48-issue hole diagnostic. No model selection."""
import numpy as np
import pandas as pd
from climate import ARCH, HERE, OUT, digest, dump, read, table
from scores import Blocks, Macro, SEEDS, ENDPOINTS, stats
from holes import panels, fingerprint


def main():
    h = HERE / "holes"
    receipt = read(h / "holes.json")
    assert receipt["skipped"] == 0 and digest(ARCH / "holes.py") == receipt["program"]
    panel = {}
    baseline = pd.read_csv(h / "hole_members.csv", dtype={"model": str})
    checks = {}
    for layout, ts, x, g, q, groups, y in panels():
        key = fingerprint(ts, x, g, q, groups, y)
        assert key == receipt["inputs"][layout]
        order = ts.argsort()
        mask = np.isfinite(y[order])
        blocks = Blocks(ts[order], q)
        engine = Macro(blocks, mask, 1)
        for tag in ("111","gpt3"):
            for seed in SEEDS:
                name = f"{tag}_{seed}"
                file = OUT / "holes" / name / f"{layout}.npz"
                checks[f"{name}/{layout}"] = digest(file)
                with np.load(file) as packet:
                    assert str(packet["key"]) == receipt["program"] + key + receipt["inputs"][name]
                    pred = packet["pred"]
                for p, case in zip(pred, ("intact", "hole"), strict=True):
                    err = (p.astype(float) - y)[order]
                    v = engine.evaluate(err)[:, 0, 0]
                    row = baseline.query("layout == @layout and model == @tag and seed == @seed and mask == @case")
                    np.testing.assert_allclose(v[0], row[ENDPOINTS].to_numpy()[0], atol=1e-9, rtol=0)
                    panel.setdefault((tag, case), []).append(v)
    assert all(len(v) == 6 for v in panel.values())
    changes = {case: np.mean(panel["gpt3", case], axis=0) - np.mean(panel["111", case], axis=0)
               for case in ("intact", "hole")}
    changes["hole-minus-intact"] = changes["hole"] - changes["intact"]
    primary = {k:v[:,0] for k, v in changes.items()}
    summary = stats(primary, simultaneous=list(primary))
    print(summary.to_string(index=False))
    table(h / "exploratory.csv", summary)
    dump(h / "exploratory.json", dict(
        purpose="Post hoc uncertainty after reviewing the hole means. Fixed 48 monitoring issues. "
        "Three simultaneous 0 h contrasts, GPT3 graph minus original. Negative means lower RMSE. "
        "Last row is the change in the error penalty from masking nearby stations.",
        program=digest(__file__), source=digest(h / "holes.json"),
        valid_now=int(mask[...,0].sum()), sites_now=int(mask[...,0].any(0).sum()),
        blocks=blocks.records(), predictions=checks))


if __name__ == "__main__":
    main()
