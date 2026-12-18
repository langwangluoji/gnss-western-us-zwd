"""Recheck the 3-hour gap with paired blocks and a forecast issued before outage."""

from metrics import bootstrap
from state import t, np, ev, obs, gpu, sp, extra, tr, out, here, Model
from score import macro
from couple import Model as Combined
import joint, pandas as pd, sys


@t.no_grad()
def predict(net, ids, gap, shift):
    ticks = gpu(tr.orig)
    h = ticks[:6].clone()

    def f():
        x = obs.read_history(h[:, None, None] - int(obs.hours[0]) - shift, ids[:, None])
        if gap:
            x[..., -gap:] = float("nan")
        return (
            net(
                x,
                obs.g[ids].expand(6, -1, -1),
                obs.d.expand(6, -1, -1),
                t.ones_like(x[..., 0], dtype=t.bool),
                h - shift,
            )[0]
            * 45
            + 80
        )

    stream = t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        for _ in range(3):
            f()
    t.cuda.current_stream().wait_stream(stream)
    graph = t.cuda.CUDAGraph()
    with t.cuda.graph(graph):
        value = f()
    rows = []
    for tick in ticks.split(6):
        h.copy_(tick)
        graph.replay()
        rows.append(value.clone())
    t.testing.assert_close(rows[-1], f(), atol=0.001, rtol=1e-5)
    y = (
        ev.gd[ticks[:, None, None] + ev.future - int(obs.hours[0])]
        .transpose(1, 3)
        .squeeze(3)
    )
    return (t.cat(rows)[:, :, shift:] - y[:, :, : 7 - shift]).cpu().numpy()


def main(final):
    sp["layouts"].update(extra)
    cache = out / "gaps"
    cache.mkdir(exist_ok=True)
    data = {}
    rows = []
    stress = pd.read_csv(here / "stress.csv")
    for arm in ["joint", "transport", "filter", "early"] + (
        ["coupled"] if final else []
    ):
        for seed in (17, 42):
            base = arm in ("joint", "early")
            path = joint.out / f"joint_{seed}" if base else out / f"{arm}_{seed}"
            net = (
                (
                    joint.Model("joint")
                    if base
                    else Combined(arm) if arm == "coupled" else Model(arm)
                )
                .cuda()
                .eval()
            )
            net.load_state_dict(
                t.load(path / "final.pt", map_location="cpu", weights_only=True)
            )
            fn = cache / f"{arm}_{seed}.npy"
            if not fn.exists():
                a = np.stack(
                    [
                        predict(
                            net,
                            gpu(sp["layouts"][key]),
                            0 if arm == "early" else 3,
                            3 if arm == "early" else 0,
                        )
                        for key in sorted(sp["layouts"])
                    ]
                )
                np.save(fn, a)
            a = np.load(fn)
            assert len(a) == 15
            if arm not in ("early", "coupled"):
                ref = stress[
                    (stress.arm == arm)
                    & (stress.seed == seed)
                    & (stress.test == "gap3")
                ].sort_values("layout")
                np.testing.assert_allclose(
                    [macro(e[None])[1:].mean() for e in a], ref.mean1_6, atol=0.001
                )
            if arm == "early":
                np.testing.assert_array_equal(
                    np.isfinite(a), np.isfinite(data["joint", seed][..., :4])
                )
            if arm != "early":
                np.testing.assert_array_equal(
                    np.isfinite(a), np.isfinite(data.get(("joint", seed), a))
                )
            data[arm, seed] = a
            for j, pct in enumerate((10, 20, 40, 60, 80)):
                h = macro(a[j::5])
                rows.append(
                    [
                        arm,
                        seed,
                        pct,
                        h[0],
                        h[1:4].mean(),
                        h[1:].mean() if len(h) == 7 else np.nan,
                    ]
                )
            print(arm, seed, flush=True)
    if not final:
        return
    df = pd.DataFrame(rows, columns="arm seed pct h0 mean1_3 mean1_6".split())
    print(df.groupby("arm").mean())
    df.to_csv(here / "gap3.csv", index=False, float_format="%.7f")
    results = []
    for short in (False, True):
        blocks = {}
        for k, a in data.items():
            if not short and k[0] == "early":
                continue
            if short:
                # Repeat h1-h3 to reuse the identical six-lead block-mean routine.
                a = a[..., [0, 1, 2, 3, 1, 2, 3]]
            blocks[k] = np.mean([bootstrap(a[i::5]) for i in range(5)], 0)
        for arm, ref in [
            ("transport", "joint"),
            ("transport", "filter"),
            ("coupled", "joint"),
            ("coupled", "transport"),
        ] + (
            [("transport", "early"), ("joint", "early"), ("coupled", "early")]
            if short
            else []
        ):
            diff = np.stack(
                [blocks[arm, s][:, 1] - blocks[ref, s][:, 1] for s in (17, 42)]
            )
            avg = diff.mean(0)
            results.append(
                [
                    arm,
                    ref,
                    3 if short else 6,
                    *diff[:, 0],
                    avg[0],
                    *np.quantile(avg[1:], [0.025, 0.975]),
                ]
            )
    df = pd.DataFrame(results, columns="arm ref end seed17 seed42 diff lo hi".split())
    df.to_csv(here / "gap_pairs.csv", index=False, float_format="%.7f")
    print(df)


if __name__ == "__main__":
    main("partial" not in sys.argv)
