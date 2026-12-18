from arrival import *


@t.no_grad()
def run(start, end, warm):
    label = f"{start}_{end}_" + ("warm" if warm else "cold")
    t.backends.cuda.matmul.allow_tf32 = True
    records = []
    legacy = (start, end, warm) == (4, 8, False)
    for seed in (17, 42):
        net = joint.Model("joint").cuda().eval()
        path = joint.out / f"joint_{seed}" / "final.pt"
        assert sha(path) == manifest.loc[("joint", seed), "weights"]
        net.load_state_dict(t.load(path, map_location="cpu", weights_only=True))
        for key in sorted(k for k in layouts if k.endswith(f"_0.{start}")):
            full = key.replace(f"_0.{start}", f"_0.{end}")
            ids = gpu(layouts[key])
            new = gpu(sorted(set(layouts[full]) - set(layouts[key])))
            assert len(ids) + len(new) == len(layouts[full])
            assert set(groups[ids.cpu().numpy()]).isdisjoint(groups[new.cpu().numpy()])
            assert set(groups[new.cpu().numpy()]).isdisjoint(
                {site[i] for i in geom["dev_ids"]}
            )
            q = t.cat([obs.g[cal], obs.g[new]])
            n = len(obs.g[cal])
            T, B = operators(q, seed)
            outputs = {}

            def append(k, p, s):
                outputs.setdefault(k, []).append(t.stack([p, s], -1).cpu().numpy())

            ends = np.load(cache / f"{seed}_{key}_1.npz")["ends"][::4]
            assert ends.max() + 6 < 429528 and not set(groups[cal]) & set(
                groups[layouts[full]]
            )
            for h in gpu(ends).split(6):
                pos = h[:, None, None] - int(hours[0])
                x = obs.read_history(pos, ids[:, None])
                y = obs.z[pos[:, 0], new]

                def predict(x, g, q):
                    mu, _, (sd, r, f) = net(
                        x,
                        g.expand(len(h), -1, -1),
                        q.expand(len(h), -1, -1),
                        t.ones_like(x[..., 0], dtype=t.bool),
                        h,
                    )
                    return mu * 45 + 80, sd, r, f

                if warm:
                    latest = obs.read_history(pos, new[:, None])
                    latest[..., -1] = float("nan")
                    p, s, r, f = predict(
                        t.cat([x, latest], 1), obs.g[t.cat([ids, new])], q
                    )
                else:
                    p, s, r, f = predict(x, obs.g[ids], q)
                append("old", p[:, :n], s[:, :n])
                t.backends.cuda.matmul.allow_tf32 = False
                for name, U, V in [
                    ("original", t.ones_like(T), t.eye(len(q), device=q.device)),
                    ("localized", T, B),
                    ("taper", T, t.eye(len(q), device=q.device)),
                ]:
                    append(name, *update(p, s, r, f, n, y, U, V))
                t.backends.cuda.matmul.allow_tf32 = True
                fresh = x.new_full((len(h), len(new), x.shape[-1]), float("nan"))
                if warm:
                    fresh = latest
                fresh[..., -1] = y
                append(
                    "direct",
                    *predict(
                        t.cat([x, fresh], 1), obs.g[t.cat([ids, new])], obs.g[cal]
                    )[:2],
                )
            outputs = {k: np.concatenate(a) for k, a in outputs.items()}
            ref = np.load(cache / f"{seed}_{key}_1.npz")
            target = ref["data"][::4, :, 0, :7] - ref["errors"][::4]
            for pair in outputs.values():
                pair[..., 0] -= target
            np.savez(out / f"gain_{label}_{seed}_{key}.npz", **outputs)
            print(label, seed, key, flush=True)


if __name__ == "__main__":
    for a, b in [(4, 8), (2, 4), (1, 2), (6, 8)]:
        for w in (False, True):
            run(a, b, w)
