"""Remove new-station innovations only; retain both ordinary prediction passes."""

from window import *


class NoNewInnovation(joint.Model):
    def predict(self, x, g, q, active, i):
        # The parent uses active for its innovation mask. Restore all stations
        # for both ordinary encoder passes, so only that mask differs.
        return super().predict(x, g, q, t.ones_like(active), i)


@t.inference_mode()
def run():
    t.backends.cuda.matmul.allow_tf32 = True
    for seed in [17, 42]:
        net = NoNewInnovation("joint").cuda().eval()
        path = joint.out / f"joint_{seed}" / "final.pt"
        assert sha(path) == manifest.loc[("joint", seed), "weights"]
        net.load_state_dict(t.load(path, map_location="cpu", weights_only=True))
        for a, b in cases:
            for key in sorted(k for k in layouts if k.endswith(f"_0.{a}")):
                full = key.replace(f"_0.{a}", f"_0.{b}")
                ids = gpu(layouts[key])
                new = gpu(sorted(set(layouts[full]) - set(layouts[key])))
                assert not set(groups[layouts[full]]) & {
                    site[i] for i in geom["dev_ids"]
                }
                g = obs.g[t.cat([ids, new])]
                ref = np.load(cache / f"{seed}_{key}_0.npz")
                target = ref["data"][:, :, 0, :7] - ref["errors"]
                for w in (1, 6):
                    dest = folder / f"gate_{a}_{b}_{w}_{seed}_{key}.npz"
                    if dest.exists():
                        continue
                    parts = []
                    valid = total = 0
                    for h in gpu(orig).split(12):
                        pos = h[:, None, None] - int(hours[0])
                        x = obs.read_history(pos, ids[:, None])
                        z = obs.read_history(pos, new[:, None])
                        z[..., : -w - 1] = float("nan")
                        current = z[..., -1].isfinite()
                        valid += (
                            (current & z[..., -169:-1].isfinite().any(-1)).sum().item()
                        )
                        total += current.sum().item()
                        active = t.ones(len(h), len(g), device=g.device, dtype=t.bool)

                        def predict():
                            return (
                                (
                                    net(
                                        t.cat([x, z], 1),
                                        g.expand(len(h), -1, -1),
                                        obs.d.expand(len(h), -1, -1),
                                        active,
                                        h,
                                    )[0]
                                    * 45
                                    + 80
                                )
                                .cpu()
                                .numpy()
                            )

                        if not parts:
                            on = predict()
                            old = np.load(folder / dest.name[5:])["e"][: len(h), ..., 0]
                            np.testing.assert_allclose(
                                on - target[: len(h)], old, atol=0.001
                            )
                            keep = z
                            z = obs.read_history(pos, new[:, None])
                            if w == 1:
                                z[..., :-1] = float("nan")
                            tag = f"{a}_{b}_" + ("cold" if w == 1 else "warm")
                            prefix = "" if tag == "4_8_cold" else tag + "_"
                            archive = np.load(out / f"arrive_{prefix}{seed}_{key}.npz")[
                                "direct"
                            ][: len(h), ..., 0]
                            delta = abs(predict() - target[: len(h)] - archive)
                            avg, peak = np.nanmean(delta), np.nanmax(delta)
                            assert avg < 0.01 and peak < 0.5, (avg, peak)
                            z = keep
                        active[:, len(ids) :] = False
                        parts.append(predict())
                    result = np.concatenate(parts)
                    assert np.isfinite(result).all()
                    np.savez(
                        dest,
                        e=result - target,
                        valid=valid,
                        total=total,
                        avg=avg,
                        peak=peak,
                    )
                    print(dest.name, flush=True)


if __name__ == "__main__":
    run()
