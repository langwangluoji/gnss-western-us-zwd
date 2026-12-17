"""Replay both joint runs and audit reference forecasts and matrix inversions."""

import inspect, textwrap, joint
from joint import Model, obs, t, tr, np, gpu, sp, extra, out, ev, here
import pandas as pd


def direct():
    src = textwrap.dedent(inspect.getsource(Model.forward))
    i = src.index("inv = self.eye16")
    j = src.index("fq = ", i)
    exec(
        src[:i] + "inv = t.linalg.solve(mat, self.eye16)\n        " + src[j:],
        vars(joint),
    )
    Model.forward = joint.forward


@t.no_grad()
def replay(exact=False):
    sp["layouts"].update(extra)
    rows = []
    for seed in [17, 42]:
        folder = out / f"joint_{seed}"
        net = Model("joint").cuda().eval()
        net.load_state_dict(
            t.load(folder / "final.pt", map_location="cpu", weights_only=True)
        )
        for path in (folder, folder / "dense"):
            data = np.load(path / "errors.npz")
            for name, expected in zip(data["layouts"], data["errors"]):
                ids = gpu(sp["layouts"][name])
                errors = []
                stats = []
                for h in gpu(data["origins"]).split(6):
                    pos = h[:, None, None] - int(obs.hours[0])
                    x = obs.read_history(pos, ids[:, None])
                    p = net(
                        x,
                        obs.g[ids].expand(len(h), -1, -1),
                        obs.d.expand(len(h), -1, -1),
                        t.ones_like(x[..., 0], dtype=t.bool),
                        h,
                    )[0]
                    y = ev.gd[pos + ev.future].transpose(1, 3).squeeze(3)
                    errors.append(p * 45 + 80 - y)
                    mask = x[..., -2:].isfinite().all(-1)
                    a = net.prior[1] * 45 + 80 - x[..., -1]
                    b = x[..., -2] - x[..., -1]
                    stats.append(
                        t.stack(
                            [
                                net.inverse_error,
                                mask.sum(),
                                a.masked_fill(~mask, 0).double().square().sum(),
                                b.masked_fill(~mask, 0).double().square().sum(),
                            ]
                        )
                    )
                actual = t.cat(errors).cpu().numpy()
                assert np.array_equal(np.isfinite(actual), np.isfinite(expected))
                if not exact:
                    np.testing.assert_allclose(actual, expected, atol=0.001, equal_nan=True)
                arr = t.stack(stats).cpu().numpy()
                _, n, a, b = arr.sum(0)
                rows.append(
                    [
                        seed,
                        name,
                        arr[:, 0].max(),
                        np.nanmax(abs(actual - expected)),
                        int(n),
                        (a / n) ** 0.5,
                        (b / n) ** 0.5,
                    ]
                )
    df = pd.DataFrame(
        rows,
        columns="seed layout inverse_residual replay_mm n prior_rmse persistence_rmse".split(),
    )
    print(df.describe())
    df.to_csv(here / ("direct.csv" if exact else "audit.csv"), index=False)


if __name__ == "__main__":
    replay()
    direct()
    replay(True)
