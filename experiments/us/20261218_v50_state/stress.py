"""Paired station blackout and prior diagnostics. Never pass labels to the model."""

from state import t, np, ev, obs, gpu, sp, extra, tr, out, here, Model, arms
import joint
from score import macro
import pandas as pd


@t.no_grad()
def run():
    sp["layouts"].update(extra)
    rows = []
    prior = []
    for seed in (17, 42):
        for arm in ["joint", "temporal", *arms]:
            base = arm in ["joint", "temporal"]
            path = (joint.out if base else out) / f"{arm}_{seed}"
            net = (joint.Model(arm) if base else Model(arm)).cuda().eval()
            net.load_state_dict(
                t.load(path / "final.pt", map_location="cpu", weights_only=True)
            )
            tests = ["full", "gap1", "gap3"]
            if arm == "transport":
                tests += ["reverse", "still", "fixed"]
            for folder in (path, path / "dense"):
                data = np.load(folder / "errors.npz")
                for name, expected in zip(data["layouts"], data["errors"]):
                    ids = gpu(sp["layouts"][name])
                    for mode in tests:
                        net.control = mode
                        errors = []
                        stats = []
                        for h in gpu(tr.orig).split(6):
                            pos = h[:, None, None] - int(obs.hours[0])
                            x = obs.read_history(pos, ids[:, None])
                            if mode.startswith("gap"):
                                x[..., -int(mode[-1]) :] = float("nan")
                            p, _, (s, r, f) = net(
                                x,
                                obs.g[ids].expand(len(h), -1, -1),
                                obs.d.expand(len(h), -1, -1),
                                t.ones_like(x[..., 0], dtype=t.bool),
                                h,
                            )
                            y = ev.gd[pos + ev.future].transpose(1, 3).squeeze(3)
                            errors.append(p * 45 + 80 - y)
                            if not base:
                                z = net.trace
                                if mode.startswith("gap"):
                                    assert not z[:, :, -int(mode[-1]) :, 4].any()
                                if mode == "full":
                                    ok = z[:, :, -1, 8].bool() & x[..., -2].isfinite()
                                    gain = z[:, :, -1, 4]
                                    err = z[:, :, -1, 7] * 45
                                    stats.append(
                                        t.stack(
                                            [
                                                err.square(),
                                                (x[..., -1] - x[..., -2]).square(),
                                                gain,
                                                net.speed,
                                                z[:, :, -1, 5].abs() * 45,
                                                z[:, :, -1, 6].abs() * 45,
                                                z[:, :, -1, 1] * 45**2,
                                                z[:, :, -1, 3] * 45**2,
                                                t.ones_like(gain),
                                            ],
                                            -1,
                                        )
                                        .masked_fill(~ok[..., None], 0)
                                        .double()
                                        .sum((0, 1))
                                    )
                        e = t.cat(errors).cpu().numpy()
                        np.testing.assert_array_equal(
                            np.isfinite(e), np.isfinite(expected)
                        )
                        if mode == "full":
                            np.testing.assert_allclose(e, expected, atol=0.001)
                            if stats:
                                a = t.stack(stats).sum(0).cpu().numpy()
                                n = a[-1]
                                a = a[:-1] / n
                                a[:2] = a[:2] ** 0.5
                                prior.append([seed, arm, name, int(n), *a])
                        h = macro(e[None])
                        rows.append([seed, arm, name, mode, h[0], h[1:].mean(), h[6]])
            print(seed, arm, flush=True)
    df = pd.DataFrame(rows, columns="seed arm layout test h0 mean1_6 h6".split())
    df.to_csv(here / "stress.csv", index=False, float_format="%.7f")
    print(df.groupby(["arm", "test"])[["h0", "mean1_6", "h6"]].mean())
    df = pd.DataFrame(
        prior,
        columns="seed arm layout n prior_rmse persistence_rmse gain speed_kmh transport_abs source_abs prior_var posterior_var".split(),
    )
    df.to_csv(here / "prior.csv", index=False, float_format="%.7f")
    print(df.groupby("arm").mean(numeric_only=True).to_string())


if __name__ == "__main__":
    run()
