import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "20261216_v40_evolution"))
import train as tr
from run import groups, sp, gpu, root, np, t


def plan(seed, mode, n):
    z = np.load(root / f"refinement_v4_backbone/samples_{seed}.npz")
    q = z["query"][: 2 * n].copy()
    issue = z["issues"][: 2 * n]
    assert issue.max() + 6 < 429528
    fit = np.array(sp["fit"])
    if mode == "nohole":
        a = z["context"][: 2 * n]
        c = np.zeros((2 * n, 365), np.int32)
        m = np.zeros_like(c, bool)
        for i, row in enumerate(a):
            ids = np.flatnonzero(row)
            c[i, : len(ids)] = ids
            m[i, : len(ids)] = True
    else:
        # Identical target pool and queries. Only reference subsets vary.
        rng = np.random.default_rng(seed + 580)
        sites = rng.permutation(np.unique(groups[fit]))
        pool = fit[np.isin(groups[fit], sites[:180])]
        refs = fit[~np.isin(groups[fit], sites[:180])]
        q = np.array([rng.choice(pool, 64, False) for _ in issue])
        c = np.array([rng.choice(refs, 182, False) for _ in issue])
        if mode == "fixed":
            c[:] = c[0]
        m = np.ones_like(c, bool)
    assert np.isin(c[m], fit).all() and np.isin(q, fit).all()
    for i in range(0, len(c), 128):
        s = slice(i, i + 128)
        assert not (
            (groups[c[s, :, None]] == groups[q[s, None, :]]) & m[s, :, None]
        ).any()
    return [gpu(x.reshape(n, 2, *x.shape[1:])) for x in (c, m, q, issue)]


if __name__ == "__main__":
    for mode in ["nohole", "fixed", "rotating"]:
        tr.out = root / "v58_transfer" / mode
        tr.out.mkdir(parents=True,exist_ok=True)
        for seed in (17, 42):
            folder = tr.out / f"blind_{seed}"
            if (folder / "done").exists():
                continue
            print(mode, seed, flush=True)
            tr.train(
                seed, "blind", plan(seed, mode, 26000 if mode == "nohole" else 8000)
            )
            t.cuda.empty_cache()
