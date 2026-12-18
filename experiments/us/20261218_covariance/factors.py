"""Replay the v4.8 prior using references only. Validate archived outputs."""

from pathlib import Path
import sys, hashlib, numpy as np, pandas as pd

here = Path(__file__).resolve().parent
v49 = here.parent / "20261217_v49_field_memory"
sys.path.insert(0, str(v49))
from replay import joint, obs, t, gpu, layouts, cal, manifest, cache, sha, orig, hours
from density import groups
from run import geom, site
from model import links, gather, normalize

out = joint.root / "covariance_2019"
out.mkdir(exist_ok=True)
hashes = pd.read_csv(v49 / "archive.csv").set_index(["seed", "layout"])
assert set(groups[cal]).isdisjoint({site[k] for k in geom["dev_ids"]})


@t.no_grad()
def produce():
    rows = []
    for seed in (17, 42):
        net = joint.Model("joint").cuda().eval()
        path = joint.out / f"joint_{seed}" / "final.pt"
        assert sha(path) == manifest.loc[("joint", seed), "weights"]
        net.load_state_dict(t.load(path, map_location="cpu", weights_only=True))
        for name in sorted(layouts):
            ids = gpu(layouts[name])
            g = obs.g[ids]
            for fit in [1, 0]:
                src = cache / f"{seed}_{name}_{fit}.npz"
                assert (
                    sha(src)
                    == hashes.loc[(seed, name), "fit_sha" if fit else "dev_sha"]
                )
                data = np.load(src)
                ends = data["ends"]
                if fit:
                    assert ends.max() + 6 < 429528
                else:
                    np.testing.assert_array_equal(ends, orig)
                q = obs.g[cal] if fit else obs.d
                parts = []
                for h in gpu(ends).split(6):
                    x = obs.read_history(h[:, None, None] - int(hours[0]), ids[:, None])
                    p, _, (sd, r, f) = net(
                        x,
                        g.expand(len(h), -1, -1),
                        q.expand(len(h), -1, -1),
                        t.ones_like(x[..., 0], dtype=t.bool),
                        h,
                    )
                    parts.append(
                        t.cat(
                            [(p * 45 + 80)[..., None], sd[..., None], r[..., None], f],
                            -1,
                        )
                    )
                a = t.cat(parts).cpu().numpy()
                delta = np.max(
                    abs(
                        np.concatenate([a[..., 0], a[..., 1]], -1)
                        - data["data"][:, :, 0, :14]
                    )
                )
                assert delta < 0.001 and np.isfinite(a).all() and (a[..., 1] > 0).all()
                assert np.max(np.square(a[..., 3:]).sum(-1)) < 0.901
                dest = out / src.name
                np.savez(
                    dest,
                    sd=a[..., 1],
                    rho=a[..., 2],
                    f=a[..., 3:],
                    error=data["errors"],
                    ends=ends,
                )
                rows.append([seed, name, fit, delta, sha(src), sha(dest)])
            print(seed, name, flush=True)
    pd.DataFrame(
        rows, columns="seed layout fit max_mm source_sha factor_sha".split()
    ).to_csv(here / "replay.csv", index=False)


if __name__ == "__main__":
    produce()
