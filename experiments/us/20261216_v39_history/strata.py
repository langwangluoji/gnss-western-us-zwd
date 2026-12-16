"""Origin-matched scene diagnostics at 20% density."""

from compare import root, here, csv, np, macro
import json

cfg = json.loads((root / "tongji_v3/formal_01/contract.json").read_bytes())
data = root / "data_v1"
geom = np.load(data / "geometry.npz")["dev"]
z = np.load(data / "train.npy", mmap_mode="r")[:, :, 0]
orig = np.array(cfg["origins"]) - np.load(data / "hours.npy")[0]
rates = []
fractions = []
for name, ids in cfg["split"]["layouts"].items():
    if name.endswith("0.2"):
        obs = z[orig[:, None], ids]
        rates.append(np.nanmedian(abs(obs - z[orig[:, None] - 3, ids]), axis=1))
        fractions.append(np.isfinite(obs).mean(1))
rates = np.array(rates)
assert rates.shape == (3, 180)
with (here / "scenes.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow("model seed scene h0 mean1_6 h6 delta6".split())
    for seed in (17, 42):
        files = {"h168": root / f"p8_scale/omit_{seed}/errors.npz"}
        for path in sorted((root / "p9_history").glob(f"*_{seed}/done")):
            files[path.parent.name[:-3]] = path.parent / "errors.npz"
        for arm, path in files.items():
            e = np.load(path)["errors"][1::3]
            groups = {
                "fast": rates >= np.quantile(rates, 0.75),
                "other": rates < np.quantile(rates, 0.75),
            }

            def write(label, a):
                r = macro(a)
                w.writerow(
                    [
                        arm,
                        seed,
                        label,
                        r[0],
                        r[1:].mean(),
                        r[6],
                        macro(a[..., 6] - a[..., 0]),
                    ]
                )

            for label, sel in groups.items():
                write(label, np.where(sel[:, :, None, None], e, np.nan))
            for label, s in [
                ("high", geom[:, 2] >= 1 / 3),
                ("low", geom[:, 2] < 1 / 3),
                ("coast", geom[:, 7] < 0.2),
                ("inland", geom[:, 7] >= 0.2),
            ]:
                write(label, e[:, :, s])
print("3h rate Q75 mm", np.quantile(rates, 0.75), "now fraction", np.mean(fractions))
