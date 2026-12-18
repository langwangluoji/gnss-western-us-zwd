"""Station-block sign flips, checkpoint updates and mask audit."""

from paired53 import *
import torch as t
from records import sha


def check_weights():
    original = (
        pd.read_csv(here.parent / "20261217_v48_joint/manifest.csv")
        .set_index(["arm", "seed"])
        .weights
    )
    audit = []
    for seed in [17, 42]:
        src = root / f"v48_joint/joint_{seed}/final.pt"
        assert sha(src) == original.loc[("joint", seed)]
        before = t.load(src, map_location="cpu", weights_only=True)
        for arm in methods[1:5]:
            dest = out / f"{arm}_{seed}/final.pt"
            now = t.load(dest, map_location="cpu", weights_only=True)
            assert all(t.isfinite(v).all() for v in now.values())
            drift = (
                sum(
                    (now[k].double() - v.double()).square().sum().item()
                    for k, v in before.items()
                )
                ** 0.5
            )
            norm = (
                now["exchange.project.weight"].norm().item() if arm != "continue" else 0
            )
            assert drift > 0 and (norm > 0 or arm == "continue")
            audit.append([seed, arm, drift, norm])
    pd.DataFrame(
        audit, columns=["seed", "arm", "trunk_l2_change", "new_projection_l2"]
    ).to_csv(here / "updates.csv", index=False)


def test():
    # Same random sign for every seed, layout and station within a block.
    zone = np.unique(
        np.floor(geo["dev"][:, :2] * 1000 / 150), axis=0, return_inverse=True
    )[1].ravel()
    rng = np.random.default_rng(5300)
    signs = rng.choice([-1.0, 1.0], size=(10000, int(zone.max() + 1)))[:, zone]

    def station(d, method):
        e = predictions(d, method).astype(float)
        return np.nanmean(np.sqrt(np.nanmean(e**2, axis=2))[..., 1:], axis=(1, 3))

    data = {}
    for d in densities:
        y = station(d, "mobile")
        for ref in methods:
            if ref != "mobile":
                data[d, ref] = y - station(d, ref)
    rows = []
    for d in [0, *densities]:
        for ref in methods:
            if ref == "mobile":
                continue
            delta = np.mean(
                [data[k, ref] for k in (densities if not d else [d])], axis=0
            )
            valid = np.isfinite(delta).all(0)
            a = delta[:, valid].mean(0)
            prob = (
                1 + (abs(signs[:, valid] @ a) >= abs(a.sum()) - 1e-10).sum()
            ) / 10001
            rows.append(
                [
                    d,
                    ref,
                    valid.sum(),
                    len(set(zone[valid])),
                    *delta[:, valid].mean(1),
                    a.mean(),
                    prob,
                ]
            )
    df = pd.DataFrame(
        rows, columns="density ref n blocks seed17 seed42 delta p".split()
    )
    order = df.p.argsort()
    df.loc[order, "holm"] = np.maximum.accumulate(
        df.p.values[order] * np.arange(len(df), 0, -1)
    ).clip(0, 1)
    table = pd.read_csv(here / "pairs.csv")
    table = table[(table.arm == "mobile") & (table.lead == "future")].set_index(
        ["density", "ref"]
    )
    for x in df.itertuples():
        assert abs(x.delta - table.loc[(x.density, x.ref), "delta"]) < 1e-6
    df.to_csv(here / "signflip.csv", index=False)
    print(df.head(6).round(6).to_string(index=False))


if __name__ == "__main__":
    check_weights()
    test()
