"""Paired station macro RMSE, disjoint time/space block resampling, influence diagnostics."""

import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "20261218_v51_integrated"))
from blocks import summarise, np
from records import pd, geo, root, archive
import warnings

warnings.filterwarnings("ignore", message="Mean of empty slice")
out = root / "v56_transport"
methods = ["base", "continue", "control", "static", "mobile", "halt", "reverse"]
keys = sorted(archive.loc[17].index)
densities = [10, 20, 40, 60, 80]
comparisons = [("mobile", ref) for ref in methods if ref != "mobile"] + [
    ("static", "control"),
    ("control", "base"),
    ("control", "continue"),
    ("static", "continue"),
]


def predictions(d, arm):
    paths = [
        (root / "v53_eulag" / "matched" if arm == "continue" else out)
        / f"e_{arm}_{s}_{key}.npy"
        for s in [17, 42]
        for key in keys
        if key.endswith(f"0.{d//10}")
    ]
    assert len(paths) == 6
    return np.stack([np.load(p) for p in paths]).reshape(2, 3, 180, 223, 7)


def run():
    df = pd.read_csv(here / "scores.csv")
    old = pd.read_csv(here.parent / "20261218_v53_eulag/scores.csv")
    df = pd.concat([df, old[old.arm == "continue"]])
    assert len(df) == 210 and df.select_dtypes("number").notna().all().all()
    summary = (
        df.groupby(["density", "arm"]).mean(numeric_only=True).drop(columns=["seed"])
    )
    sums = {}
    terrain = []
    costs = []
    rows = []
    height = geo["dev"][:, 2] * 3000
    for d in densities:
        E = {arm: predictions(d, arm) for arm in methods}
        for arm, e in E.items():
            assert np.array_equal(np.isfinite(e), np.isfinite(E["base"]))
            point, tm, sp = summarise(e)
            sums[d, arm] = point, tm, sp
            expected = summary.loc[(d, arm), ["h0", "future", "h6"]].values
            np.testing.assert_allclose(point.mean(0), expected, atol=1e-6)
            rmse = np.sqrt(np.nanmean(e.astype(float) ** 2, axis=2))
            for label, mask in [
                ("low", height < 500),
                ("mid", (height >= 500) & (height < 1500)),
                ("high", height >= 1500),
            ]:
                h = np.nanmean(rmse[:, :, mask], axis=(0, 1, 2))
                terrain.append([d, arm, label, h[0], h[1:].mean(), h[-1]])
        for a, b in comparisons:
            for name, ix in [("now", [0]), ("future", list(range(1, 7))), ("h6", [6])]:
                e = E[b][..., ix].astype(float)
                shift = E[a][..., ix] - e
                power = np.nanmean(shift**2)
                offset = -2 * np.nanmean(e * shift)
                np.testing.assert_allclose(
                    power - offset, np.nanmean((e + shift) ** 2 - e**2), atol=1e-7
                )
                costs.append(
                    [d, a, b, name, np.sqrt(power), power, offset, power - offset]
                )
        print(d, flush=True)
    for d in [0, *densities]:
        for a, b in comparisons:
            ds = [d] if d else densities
            val, tb, sb = [
                np.mean([sums[k, a][i] - sums[k, b][i] for k in ds], axis=0)
                for i in range(3)
            ]
            for i, name in enumerate(["now", "future", "h6"]):
                rows.append(
                    [
                        d,
                        a,
                        b,
                        name,
                        *val[:, i],
                        val[:, i].mean(),
                        *np.quantile(tb[:, i], [0.025, 0.975]),
                        *np.quantile(sb[:, i], [0.025, 0.975]),
                    ]
                )
    for name, data, columns in [
        (
            "pairs",
            rows,
            "density arm ref lead seed17 seed42 delta time_lo time_hi space_lo space_hi",
        ),
        ("terrain", terrain, "density arm group now future h6"),
        ("influence", costs, "density arm ref lead rms_shift cost offset net_mse"),
    ]:
        pd.DataFrame(data, columns=columns.split()).to_csv(
            here / (name + ".csv"), index=False, float_format="%.8f"
        )
    summary.to_csv(here / "summary.csv", float_format="%.8f")


if __name__ == "__main__":
    run()
