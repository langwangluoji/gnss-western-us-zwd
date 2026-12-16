"""Measure attention, then perturb the history on paired development origins."""

from train import Memory, out, t, np, orig, layouts, macro
from inputs import sp, read_history, hours, gpu, g, d, gd, future
import csv
from pathlib import Path

here = Path(__file__).resolve().parent


@t.no_grad()
def run(arm, seed):
    folder = out / f"{arm}_{seed}"
    from dual import Dual
    from duration import Duration

    net = (
        (
            Duration(arm)
            if arm in ("dual24", "dual72", "dual336", "dualshared")
            else Dual(arm) if arm.startswith("dual") else Memory(arm)
        )
        .cuda()
        .eval()
    )
    net.load_state_dict(t.load(folder / "best.pt", weights_only=True))
    ref = np.load(folder / "errors.npz")["errors"][1::3]
    accum = {}
    errors = {}
    for j, name in enumerate(layouts[1::3]):
        ids = gpu(sp["layouts"][name])
        for start in range(0, len(orig), 6):
            h = gpu(orig[start : start + 6])
            pos = h[:, None, None] - int(hours[0])
            x = read_history(pos, ids[:, None])
            y = gd[pos + future].transpose(1, 3).squeeze(3)
            geom = g[ids].expand(len(h), -1, -1)
            q = d.expand(len(h), -1, -1)
            m = t.ones_like(x[:, :, 0], dtype=t.bool)
            for mode in ["full", "cut168", "cut24"] + (
                ["reverse_lag"] if arm == "flowlag" else []
            ):
                inp = x.clone()
                if mode.startswith("cut"):
                    inp[:, :, : -int(mode[3:])] = float("nan")
                e = net(inp, geom, q, m, h, mode)[0] * 45 + 80 - y
                errors.setdefault(mode, []).append(e.cpu().numpy())
                if mode != "full":
                    continue
                ok = x[:, :, -168:].isfinite().any(-1)
                span = (net.history_weights * net.caps).sum(-1)
                old = net.patch_weights[:, :, 28:].sum(-1)
                l = net.delay_weights
                delay = (l * net.delays[: l.shape[-1]]).sum(-1)
                vals = t.cat(
                    [
                        net.history_weights,
                        span[..., None],
                        old[..., None],
                        delay[..., None],
                    ],
                    -1,
                )
                high = geom[..., 2] >= 1 / 3
                coast = geom[..., 7] < 0.2
                fast = (x[:, :, -1] - x[:, :, -4]).abs()
                for label, sel in {
                    "all": ok,
                    "high": high,
                    "low": ~high,
                    "coast": coast,
                    "inland": ~coast,
                    "fast": fast >= 10,
                    "slow": fast < 10,
                    "missing": x[:, :, -1].isnan(),
                }.items():
                    accum.setdefault(label, []).append(vals[ok & sel].cpu().numpy())
    rows = []
    for label, vs in accum.items():
        v = np.vstack(vs)
        rows.append([arm, seed, label, len(v), *v.mean(0, dtype=float), v[:, 5].std()])
    contrasts = []
    for m, a in errors.items():
        e = np.concatenate(a).reshape(ref.shape)
        if m == "full":
            np.testing.assert_allclose(e, ref, atol=0.002)
        assert np.array_equal(np.isfinite(e), np.isfinite(ref))
        r = macro(e)
        contrasts.append(
            [arm, seed, m, r[0], r[1:].mean(), r[6], macro(e[..., 6] - e[..., 0])]
        )
    return rows, contrasts


if __name__ == "__main__":
    a, b = [], []
    for arm in [
        "adaptive",
        "global",
        "lag",
        "flowlag",
        "f336",
        "dual168",
        "dualauto",
        "dual24",
        "dual72",
        "dual336",
        "dualshared",
    ]:
        for seed in (17, 42):
            if (out / f"{arm}_{seed}" / "done").exists():
                x, y = run(arm, seed)
                a += x
                b += y
                print(arm, seed, "ok")
    for file, header, data in [
        (
            "weights",
            "arm seed scene count w6 w24 w72 w168 w336 nominal_span mass_older168 delay span_sd",
            a,
        ),
        ("interventions", "arm seed mode h0 mean1_6 h6 delta6", b),
    ]:
        with (here / (file + ".csv")).open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header.split())
            w.writerows(data)
