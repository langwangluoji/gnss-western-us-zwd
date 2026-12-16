"""Outage replay with unchanged weights, including held-out gap lengths."""

from ablate import arms, Ablation, out, tr, here, t, v40
import diagnose as d
import report as r
import numpy as np
import csv


@t.no_grad()
def replay(arm, seed):
    folder = (out if arm in arms else tr.root / "v40_evolution") / f"{arm}_{seed}"
    net = Ablation(arm if arm in arms else "full").cuda().eval()
    net.load_state_dict(
        t.load(folder / "final.pt", weights_only=True, map_location="cpu")
    )
    ref = np.load(folder / "errors.npz")["errors"][1::3]
    gaps = [0, 5, 12, 48, 168]
    agg = {k: [] for k in gaps}
    for name in d.layouts[1::3]:
        ids = d.gpu(d.sp["layouts"][name])
        for h in d.gpu(d.orig).split(6):
            pos = h[:, None, None] - int(d.hours[0])
            x = d.read_history(pos, ids[:, None])
            own = d.station_history(d.gd, pos, d.gpu(np.arange(len(d.d)))[:, None])
            y = d.gd[pos + d.future].transpose(1, 3).squeeze(3)
            for gap in gaps:
                a = own.clone()
                if gap:
                    a[:, :, -gap:] = float("nan")
                pred, _, (s, rho, f) = net(
                    x,
                    d.g[ids].expand(len(h), -1, -1),
                    d.d.expand(len(h), -1, -1),
                    t.ones_like(x[:, :, 0], dtype=t.bool),
                    h,
                    a,
                )
                e = pred * 45 + 80 - y
                agg[gap].append(t.stack((e, s), -1).cpu().numpy())
    for gap, z in agg.items():
        a = np.concatenate(z).reshape(*ref.shape, 2)
        e, s = a[..., 0], a[..., 1]
        assert np.array_equal(np.isfinite(e), np.isfinite(ref))
        if gap == 0:
            np.testing.assert_allclose(e, ref, atol=0.002)
        h = tr.macro(e)
        good = np.isfinite(e[..., 6])
        u = s[..., 6][good]
        yield [
            arm,
            seed,
            gap,
            h[0],
            h[1:].mean(),
            h[6],
            (np.abs(e[..., 6][good]) <= 1.644854 * u).mean(),
            3.289708 * u.mean(),
        ]


if __name__ == "__main__":
    rows = []
    for a in ["robustphysics"] + arms:
        for seed in (17, 42):
            rows.extend(replay(a, seed))
            print(a, seed, flush=True)
    r.here = here
    r.save("stress.csv", "arm seed gap h0 mean1_6 h6 coverage90_h6 width90_h6", rows)
