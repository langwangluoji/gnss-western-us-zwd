"""Fixed-weight interventions on memory only. All original reference inputs remain."""

from memory import Model, here, out, tr, ev, t, np, sp, extra, obs, gpu
import pandas as pd
from score import macro


@t.no_grad()
def check():
    rows = []
    sp["layouts"].update(extra)
    for seed in [17, 42]:
        for arm in ("field", "coupled"):
            path = out / f"{arm}_{seed}"
            net = Model(arm).cuda().eval()
            net.load_state_dict(
                t.load(path / "final.pt", map_location="cpu", weights_only=True)
            )

            def truncate(module, args):
                if net.test == "day":
                    net.valid = net.valid & (net.bounds[1:] <= 24)

            net.head.register_forward_pre_hook(truncate, prepend=True)
            for folder in [path, path / "dense"]:
                ref = np.load(folder / "errors.npz")
                for name, expected in zip(ref["layouts"], ref["errors"]):
                    ids = gpu(sp["layouts"][name])
                    for test in ["", "off", "one", "day", "isotropic", "reverse"]:
                        net.test = test
                        parts = []
                        att = []
                        for h in gpu(tr.orig).split(6):
                            pos = h[:, None, None] - int(obs.hours[0])
                            x = obs.read_history(pos, ids[:, None])
                            p = net(
                                x,
                                obs.g[ids].expand(len(h), -1, -1),
                                obs.d.expand(len(h), -1, -1),
                                t.ones_like(x[..., 0], dtype=t.bool),
                                h,
                            )[0]
                            parts.append(
                                p * 45
                                + 80
                                - ev.gd[pos + ev.future].transpose(1, 3).squeeze(3)
                            )
                            att.append(net.att.mean((0, 1)))
                        a = t.cat(parts).cpu().numpy()
                        assert np.array_equal(np.isfinite(a), np.isfinite(expected))
                        if test == "":
                            np.testing.assert_allclose(a, expected, atol=0.001)
                        h = macro(a[None])
                        mass = t.stack(att).mean(0)
                        rows.append(
                            [
                                seed,
                                arm,
                                name,
                                test or "full",
                                h[0],
                                h[1:].mean(),
                                h[6],
                                *[
                                    mass[k, net.bounds[1:] > b].sum().item()
                                    for k in (0, 6)
                                    for b in (1, 24, 72)
                                ],
                            ]
                        )
            print(arm, seed, flush=True)
    frame = pd.DataFrame(
        rows,
        columns="seed arm layout test h0 mean1_6 h6 h0_gt1 h0_gt24 h0_gt72 h6_gt1 h6_gt24 h6_gt72".split(),
    )
    frame.to_csv(here / "intervene.csv", index=False, float_format="%.7f")
    print(frame.groupby(["arm", "test"])[["h0", "mean1_6", "h6", "h6_gt24"]].mean())


if __name__ == "__main__":
    check()
