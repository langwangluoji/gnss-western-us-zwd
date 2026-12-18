"""Vary only pre-issue visibility of newly arriving stations."""

from arrival import *

windows = (1, 3, 6, 12, 24, 48, 72, 168)
cases = [(4, 8), (1, 2), (2, 4), (6, 8)]
folder = out / "windows"
folder.mkdir(exist_ok=True)


def names(a, b, w):
    return [
        folder / f"{a}_{b}_{w}_{seed}_{key}.npz"
        for seed in (17, 42)
        for key in sorted(layouts)
        if key.endswith(f"_0.{a}")
    ]


@t.inference_mode()
def sweep():
    assert len(obs.past336) == 337
    assert max(orig) + 6 < 438288
    for seed in (17, 42):
        net = joint.Model("joint").cuda().eval()
        path = joint.out / f"joint_{seed}" / "final.pt"
        assert sha(path) == manifest.loc[("joint", seed), "weights"]
        net.load_state_dict(t.load(path, map_location="cpu", weights_only=True))
        for a, b in cases:
            for key in sorted(k for k in layouts if k.endswith(f"_0.{a}")):
                full = key.replace(f"_0.{a}", f"_0.{b}")
                ids = gpu(layouts[key])
                new = gpu(sorted(set(layouts[full]) - set(layouts[key])))
                assert len(ids) + len(new) == len(layouts[full])
                assert not set(groups[layouts[full]]) & {
                    site[i] for i in geom["dev_ids"]
                }
                g = obs.g[t.cat([ids, new])]
                n = len(obs.d)
                q = t.cat([obs.d, obs.g[new]])
                T, B = operators(q, seed)
                ref = np.load(cache / f"{seed}_{key}_0.npz")
                np.testing.assert_array_equal(orig, ref["ends"])
                target = ref["data"][:, :, 0, :7] - ref["errors"]
                for w in windows:
                    dest = folder / f"{a}_{b}_{w}_{seed}_{key}.npz"
                    if dest.exists():
                        continue
                    parts = []
                    for h in gpu(orig).split(12):
                        pos = h[:, None, None] - int(hours[0])
                        x = obs.read_history(pos, ids[:, None])
                        z = obs.read_history(pos, new[:, None])
                        y = z[..., -1].clone()
                        z[..., : -w - 1] = float("nan")
                        z[..., -1] = float("nan")

                        def predict(query):
                            mu, _, (s, r, f) = net(
                                t.cat([x, z], 1),
                                g.expand(len(h), -1, -1),
                                query.expand(len(h), -1, -1),
                                t.ones(len(h), len(g), device=g.device, dtype=t.bool),
                                h,
                            )
                            return mu * 45 + 80, s, r, f

                        t.backends.cuda.matmul.allow_tf32 = True
                        p, s, r, f = predict(q)
                        t.backends.cuda.matmul.allow_tf32 = False
                        loc, _ = update(p, s, r, f, n, y, T, B)
                        t.backends.cuda.matmul.allow_tf32 = True
                        z[..., -1] = y
                        direct = predict(obs.d)[0]
                        parts.append(t.stack([direct, loc, p[:, :n]], -1).cpu().numpy())
                    data = np.concatenate(parts)
                    assert np.isfinite(data).all()
                    tmp = dest.with_suffix(".tmp.npz")
                    np.savez(tmp, e=data - target[..., None])
                    tmp.replace(dest)
                    print(dest.name, flush=True)


if __name__ == "__main__":
    sweep()
