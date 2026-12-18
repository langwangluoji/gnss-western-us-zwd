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

out = joint.root / "zwd_diagnostics"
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
                idx, e, valid, xy = links(
                    g[None], q[None], t.ones_like(g[None, :, 0], dtype=t.bool), 32
                )
                distance = xy.norm(dim=-1)
                features = []
                pred = []
                for h in gpu(ends).split(6):
                    x = obs.read_history(h[:, None, None] - int(hours[0]), ids[:, None])
                    p = net(
                        x,
                        g.expand(len(h), -1, -1),
                        q.expand(len(h), -1, -1),
                        t.ones_like(x[..., 0], dtype=t.bool),
                        h,
                    )[0]
                    pred.append(p * 45 + 80)
                    u = x[..., -1] - (net.prior[1] * 45 + 80)
                    ok = x[..., -169:-1].isfinite().any(-1) & u.isfinite()
                    a = ok[:, idx[0]]
                    value = (
                        u.nan_to_num()[:, idx[0]] * (e[..., 2] * 0.5).clamp(-1, 1).exp()
                    )
                    channels = []
                    for scale in (25, 100):
                        w = normalize(-distance / scale - e[..., 2].abs(), a)
                        m = (w * value).sum(-1)
                        diff = (value - m[..., None]) * w
                        channels.extend(
                            [
                                m,
                                (diff * e[..., 0]).sum(-1),
                                (diff * e[..., 1]).sum(-1),
                                ((w * value.square()).sum(-1) - m.square())
                                .clamp_min(0)
                                .sqrt(),
                            ]
                        )
                    features.append(t.stack(channels, -1))
                error = np.max(
                    abs(t.cat(pred).cpu().numpy() - data["data"][:, :, 0, :7])
                )
                assert error < 0.001
                dest = out / src.name
                np.savez(dest, u=t.cat(features).cpu().numpy(), ends=ends)
                rows.append([seed, name, fit, error, sha(src), sha(dest)])
            print(seed, name, flush=True)
    pd.DataFrame(
        rows, columns="seed layout fit max_mm archive_sha innovations_sha".split()
    ).to_csv(here / "audit.csv", index=False)


if __name__ == "__main__":
    produce()
