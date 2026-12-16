"""Evaluate availability gaps, free rollout and lead-specific history weights."""

from train import *
from observations import (
    read_history,
    station_history,
    hours,
    gpu,
    sp,
    g,
    gd,
    d,
    z,
    future,
)
from report import save


@t.no_grad()
def replay(arm, seed):
    folder = out / f"{arm}_{seed}"
    from outages import Robust

    model = (Robust(arm) if arm.startswith("robust") else Memory(arm)).cuda().eval()
    model.load_state_dict(
        t.load(folder / "final.pt", weights_only=True, map_location="cpu")
    )
    ref = np.load(folder / "errors.npz")["errors"][1::3]
    samples = {}
    gates = []
    for name in layouts[1::3]:
        ids = gpu(sp["layouts"][name])
        for h in gpu(orig).split(6):
            pos = h[:, None, None] - int(hours[0])
            x = read_history(pos, ids[:, None])
            own = station_history(gd, pos, gpu(np.arange(len(d)))[:, None])
            y = gd[pos + future].transpose(1, 3).squeeze(3)
            for gap in (
                [0, 2, 5, 11, 23, 71, 168]
                if arm in ["direct", "physics", "robust", "robustphysics"]
                else [0]
            ) + ([-1] if arm not in ["direct", "robust"] else []):
                available = own.clone()
                if gap > 0:
                    available[:, :, -gap:] = float("nan")
                pred = model(
                    x,
                    g[ids].expand(len(h), -1, -1),
                    d.expand(len(h), -1, -1),
                    t.ones_like(x[:, :, 0], dtype=t.bool),
                    h,
                    available,
                    "direct" if gap == -1 else "",
                )[0]
                samples.setdefault(gap, []).append((pred * 45 + 80 - y).cpu().numpy())
                if gap == 0:
                    gates.append(model.weights[own.isfinite().any(2)].cpu().numpy())
    rows = []
    for gap, v in samples.items():
        a = np.concatenate(v).reshape(ref.shape)
        assert np.array_equal(np.isfinite(a), np.isfinite(ref))
        if gap == 0:
            np.testing.assert_allclose(a, ref, atol=0.002)
        r = macro(a)
        rows.append(
            [arm, seed, gap, r[0], r[1:].mean(), r[6], macro(a[..., 6] - a[..., 0])]
        )
    return rows, [
        [arm, seed, k, *r]
        for k, r in enumerate(np.concatenate(gates).mean(0, dtype=float))
    ]


if __name__ == "__main__":
    rows = []
    gates = []
    for arm in ["direct", "roll", "lead", "physics", "robust", "robustphysics"]:
        for seed in (17, 42):
            if (out / f"{arm}_{seed}" / "done").exists():
                a, b = replay(arm, seed)
                rows.extend(a)
                gates.extend(b)
                print(arm, seed, flush=True)
    save("interventions.csv", "arm seed masked_hours h0 mean1_6 h6 delta6", rows)
    save("history_weights.csv", "arm seed lead w6 w24 w72 w168", gates)
