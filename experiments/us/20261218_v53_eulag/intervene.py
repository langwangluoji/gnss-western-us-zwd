"""Where does the motion signal disappear? Matched forward passes at 18 issue times."""

from eulag import *
from evaluate53 import layouts


@t.inference_mode()
def run():
    t.backends.cuda.matmul.allow_tf32 = False
    t.backends.cudnn.allow_tf32 = False
    rows = []
    for seed in [17, 42]:
        for arm in ["mobile", "graph", "static"]:
            net = Model(arm, seed).cuda().eval()
            net.load_state_dict(
                t.load(
                    out / f"{arm}_{seed}/final.pt",
                    map_location="cpu",
                    weights_only=True,
                )
            )
            # The frame hook runs after the station update hook; retain the final
            # issue only. Compare both passes' final predictions under intervention.
            logs = {}

            def capture(module, args, y):
                logs["injection"] = y[:, :, 3::3]

            def frame(module, args, y):
                logs["frame"] = y[:, :, 3::3]

            net.exchange.register_forward_hook(capture)
            net.frame.register_forward_hook(frame)
            for key, ids in sorted(layouts.items()):
                ix = np.arange(len(orig)).reshape(-1, 6)[::10].ravel()
                h = gpu(orig[ix])
                g = obs.g[gpu(ids)]

                def evaluate():
                    states = []
                    for batch in h.split(6):
                        x = obs.read_history(
                            batch[:, None, None] - int(hours[0]), gpu(ids)[:, None]
                        )
                        pred = net(
                            x,
                            g.expand(len(batch), -1, -1),
                            obs.d.expand(len(batch), -1, -1),
                            t.ones_like(x[..., 0], dtype=t.bool),
                            batch,
                        )[0]
                        states.append(
                            (
                                pred * 45 + 80,
                                net.exchange.displacement,
                                logs["injection"],
                                logs["frame"],
                                net.ref_hidden,
                            )
                        )
                    return [t.cat(z) for z in zip(*states)]

                net.exchange.sign = 1.0
                p, motion, inject, features, latent = evaluate()
                ref = np.load(out / f"{arm}_{seed}_{key}.npz")["p"][ix]
                diff = np.abs(p.cpu().numpy() - ref)
                assert np.isfinite(diff).all()
                repeat = evaluate()[0]
                t.testing.assert_close(p, repeat, rtol=0, atol=1e-5)

                def rms(x):
                    return x.square().mean().sqrt().item()

                for mode in (
                    ["off", "halt", "reverse"] if arm == "mobile" else ["off"]
                ):
                    if mode == "off":
                        handle = net.exchange.register_forward_hook(
                            lambda module, args, y: t.zeros_like(y)
                        )
                    else:
                        net.exchange.sign = 0.0 if mode == "halt" else -1.0
                    changed, _, _, features2, latent2 = evaluate()
                    if mode == "off":
                        handle.remove()
                    shift = changed - p
                    rows.append(
                        [
                            seed,
                            arm,
                            mode,
                            key,
                            rms(inject),
                            rms(features),
                            rms(features2 - features),
                            rms(latent),
                            rms(latent2 - latent),
                            motion.mean().item(),
                            motion.std(0, unbiased=False).mean().item(),
                            rms(shift[..., 0]),
                            rms(shift[..., 1:]),
                            shift.abs().max().item(),
                            diff.mean(),
                        ]
                    )
            print(seed, arm, flush=True)
    df = pd.DataFrame(
        rows,
        columns="seed arm mode layout injection_rms frame_rms frame_change latent_rms latent_change km_mean km_temporal_sd current_change future_change max_change replay_mae".split(),
    )
    print(df.groupby(["arm", "mode"]).mean(numeric_only=True).to_string())
    df.to_csv(here / "intervention.csv", index=False)


if __name__ == "__main__":
    run()
