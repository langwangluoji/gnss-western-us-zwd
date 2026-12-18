from report58 import here, root, cache, pd, np, hashlib
import torch


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


rows = []
for p in sorted(cache.rglob("*.pt")):
    if "probe" in str(p) or p.name == "last.pt":
        continue
    model = torch.load(p, map_location="cpu", weights_only=True)
    assert all(torch.isfinite(v).all() for v in model.values())
    path = p.relative_to(cache).as_posix()
    mode = path.split("/")[0]
    n = (
        12000
        if path.startswith("eu_")
        else 8000 if mode in ("fixed", "rotating") else 26000
    )
    if p.name == "final.pt":
        last = torch.load(p.with_name("last.pt"), map_location="cpu", weights_only=True)
        assert last["step"] == n and all(
            torch.equal(v, last["net"][k]) for k, v in model.items()
        )
    rows.append([path, n, sha(p)])
assert len(rows) == 16 and sum(r[1] for r in rows) == 288000
pd.DataFrame(rows, columns=["model", "steps", "sha256"]).to_csv(
    here / "weights.csv", index=False
)
for r in pd.read_csv(here / "replay.csv").itertuples():
    assert sha(root / r.file) == r.sha256
a = pd.read_csv(here / "benchmark.csv")
b = pd.read_csv(here.parent / "20261218_v57_frozen/scores.csv")
for k in ["idw", "cnn", "base", "joint", "control"]:
    for col in ("h0", "h1", "h6", "future"):
        np.testing.assert_allclose(
            a[a.arm == k][col].mean(),
            b[(b.arm == k) & (b.density == 20)][col].mean(),
            atol=1e-6,
        )
p = pd.read_csv(here / "conditional_joint.csv")
q = pd.read_csv(here.parent / "20261218_v57_frozen/joint.csv")
for col in ("coverage", "area", "nll"):
    np.testing.assert_allclose(
        p[p.model == "global"].groupby("kind")[col].mean(),
        q[q.law == "student"].groupby("kind")[col].mean(),
        rtol=1e-6,
    )
print("Weights, replay hashes, v5.7 point and joint baselines verified")
