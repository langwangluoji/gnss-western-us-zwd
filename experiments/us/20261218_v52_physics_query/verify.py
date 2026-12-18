"""Audit all evidence and replay a common batch after loading trained weights."""

from evolve import current_only, m
from model import *


@t.inference_mode()
def verify():
    t.backends.cuda.matmul.allow_tf32 = True
    for tag in ("", "evolution", "static"):
        loc = here / tag
        table = pd.read_csv(loc / "scores.csv")
        assert len(table) == (30 if tag == "static" else 270)
        assert np.isfinite(table.select_dtypes("number")).all().all()
        if tag != "static":
            base = table[table.arm == "base"]
            np.testing.assert_allclose(base.h0.mean(), 8.7692, atol=0.0001)
            assert len(pd.read_csv(loc / "pairs.csv")) == 216
        weights = pd.read_csv(loc / "weights.csv")
        for seed in (17, 42):
            key = keys[0]
            grid, b, e = (current_only if tag else load)(key, seed, False)
            for r in weights[weights.seed == seed].itertuples():
                path = out / tag / f"{r.arm}_{seed}.pt"
                assert sha(path) == r.sha
                net = Query(r.arm).cuda().eval()
                net.load_state_dict(t.load(path, weights_only=True, map_location="cpu"))
                pred = net(grid[:1024], b[:1024])[0] + e[:1024]
                orig = np.load(out / tag / f"e_{seed}_{key}_{r.arm}.npy").reshape(-1, 7)
                np.testing.assert_allclose(pred.cpu().numpy(), orig[:1024], atol=0.0001)
        print(tag or "residual", len(weights), "verified")


if __name__ == "__main__":
    verify()
