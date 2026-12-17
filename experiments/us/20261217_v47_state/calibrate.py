"""Blocked 80/20 split for the second stage only. No use of development labels in fitting."""

import fit
from assess import out, here, score, metrics, save, sha
from state import Update, t
import numpy as np, pandas as pd

fit.out = out / "blocked"
fit.out.mkdir(exist_ok=True)
rows = []
scales = []


@t.no_grad()
def predict(net, x):
    if net is None:
        return x[..., :7], x[..., 7:14]
    b = x.transpose(0, 2, 1, 3).reshape(-1, 24, 29)
    values = []
    for i in range(0, len(b), 4096):
        m, s = net(t.as_tensor(b[i : i + 4096], device="cuda"))
        values.append(t.cat([m, s], -1).cpu().numpy())
    a = np.concatenate(values).reshape(len(x), x.shape[2], 24, 14).transpose(0, 2, 1, 3)
    return a[..., :7], a[..., 7:]


for seed in [17, 42]:
    train = []
    hold = []
    cut = []
    start = []
    for p in sorted(out.glob(f"fit_{seed}_*.npz")):
        a = np.load(p)
        cut.append(a["ends"][7] + 6)
        start.append(a["ends"][8] - 71)
        z = np.concatenate([a["x"], a["y"]], -1)
        train.append(z[:8].transpose(0, 2, 1, 3))
        hold.append(z[8:, -24:])
    assert len(train) == 15 and max(cut) < min(start)
    train = np.concatenate(train).reshape(-1, 72, 36)
    train = t.tensor(train[np.isfinite(train[..., 29:]).any((1, 2))], device="cuda")
    h = np.concatenate(hold)
    for arm in ["base", "direct", "instant", "joint"]:
        model = None
        sig = "base"
        if arm != "base":
            fit.fit(seed, arm, train)
            f = fit.out / f"{arm}_{seed}/final.pt"
            model = Update(arm).cuda().eval()
            model.load_state_dict(t.load(f, map_location="cpu", weights_only=True))
            sig = sha(f)
        mu, sd = predict(model, h[..., :29])
        z = np.abs((mu - h[..., 29:]) / sd)
        factor = np.nanquantile(z, 0.9, axis=(0, 1, 2)) / 1.644854
        assert np.isfinite(factor).all()
        scales.append([arm, seed, max(cut), min(start), *factor, sig])
        for pct in [10, 20, 40, 60, 80]:
            e = []
            s = []
            for p in sorted(out.glob(f"dev_{seed}_*_{pct/100}.npz")):
                a = np.load(p)
                m, u = predict(model, a["x"])
                e.append(m[:, -1] - a["y"][:, -1])
                s.append(u[:, -1])
            assert len(e) == 3
            for mode, k in [("raw", 1.0), ("scaled", factor)]:
                rows.append(
                    [arm, seed, pct, mode, *score(np.stack(e), np.stack(s) * k)]
                )
save(scales, "arm seed train_end hold_start k0 k1 k2 k3 k4 k5 k6 weights", "scales.csv")
frame = save(rows, "arm seed percent mode " + metrics, "calibration.csv")
print(
    frame.groupby(["arm", "mode"])[
        ["h0", "mean1_6", "cov0", "width0", "crps0", "cov6", "width6", "crps6"]
    ]
    .mean()
    .round(5)
    .to_string()
)
