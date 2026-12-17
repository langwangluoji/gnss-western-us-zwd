"""Check analytical updates, identical base masks, and role separation."""

from build import conditional, out, t, sp, groups, np, sha, here, root, orig, names
import pandas as pd

t.manual_seed(7)
for size in [0, 3, 32]:
    x = t.randn(2, 40, 16, dtype=t.float64)
    x = x * 0.9 / (1 + x.square().sum(-1, keepdim=True)).sqrt()
    f, u = x[:, :32], x[:, 32:]
    y = t.randn(2, 32, dtype=t.float64)
    m = t.arange(32)[None, :].expand(2, -1) < size
    gain, reduction = conditional(f, u, y, m)
    ff = f[:, :size]
    c = ff @ ff.transpose(-1, -2) + t.diag_embed(1 - ff.square().sum(-1))
    w = u @ ff.transpose(-1, -2)
    k = t.linalg.solve(c, w.transpose(-1, -2)).transpose(-1, -2)
    t.testing.assert_close(gain, (k @ y[:, :size, None]).squeeze(-1))
    t.testing.assert_close(reduction, (k * w).sum(-1))
    assert reduction.min() > -1e-8 and reduction.max() < 1
print("Woodbury update equals dense conditioning")
assert not set(groups[sp["fit"]]) & set(groups[sp["calibration"]])
assert (out / "build.sha").read_text() == sha(here / "build.py")
import hashlib

assert (out / "fit.sha").read_text() == hashlib.sha256(
    (here / "fit.py").read_bytes()
    + (here / "state.py").read_bytes()
    + (out / "build.sha").read_bytes()
).hexdigest()
if len(list(out.glob("stress_*.npz"))) == 6:
    rows = []
    for seed in [17, 42]:
        for key in names:
            for stage in ["fit", "dev", "stress"]:
                if stage == "stress" and not key.endswith("0.2"):
                    continue
                p = out / f"{stage}_{seed}_{key}.npz"
                a = np.load(p)
                if stage == "fit":
                    assert max(a["ends"]) + 6 < 429528
                else:
                    np.testing.assert_array_equal(
                        a["ends"], orig if stage == "dev" else orig[6::15]
                    )
                rows.append([stage, seed, key, sha(p)])
    pd.DataFrame(rows, columns=["stage", "seed", "layout", "sha256"]).to_csv(
        here / "cache.csv", index=False
    )
    print("verified", len(rows), "cache files")
