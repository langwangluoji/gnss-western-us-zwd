"""Paired event checks for the restricted pressure branch, run with large."""

from research.ground_field_v2.v31_meteo import *


def compare():
    raw = altitude(fit_inputs(), g).astype("f")
    train = add(raw, meteo(keys, g, times), [1, 1])
    md = meteo(primary, dg, td)
    rows = []
    results = defaultdict(list)
    for seed in seeds:
        ef = np.stack([np.load(cache / f"wide_{seed}_{k}.npy") for k in keys])
        ec = np.stack([errors(seed, k, False) for k in primary])
        x, z, _ = inputs(primary, False, seed)
        local = component(ec, altitude(np.concatenate([x, z], -1), cg), cg, "crps")
        x, z, _ = inputs(primary, True, seed)
        rawdev = altitude(np.concatenate([x, z], -1), dg)
        e = np.stack([errors(seed, k, True) for k in primary]).astype(float)
        i = j = np.array([], int)
        k = np.empty((0, 4))
        b, _ = local(rawdev, i, j, k)
        masks = {
            "all": np.ones(md.shape[:-1], bool),
            "cool24": md[..., 2] <= -6,
            "pressure6": abs(md[..., 5]) >= 4,
            "wetRise6": z[..., 0, 2] >= 10,
        }
        for name, mask in [("GNSS", [0, 0]), ("TP", [1, 1]), ("regional", [1, 1])]:
            net = component(
                ef,
                train if name != "GNSS" else add(raw, meteo(keys, g, times), mask),
                g,
                "nll",
                pressure=name == "regional",
            )
            a, _ = net(add(rawdev, md, mask), i, j, k)
            val = crps(e, np.sqrt(0.5 * (a * a + b * b)))
            for label, flag in masks.items():
                for h in (0, 6):
                    v = np.where(flag, val[..., h], np.nan)
                    results[label, h, name].append(
                        (np.nansum(v, (0, 2)), np.isfinite(v).sum((0, 2)))
                    )
    rng = np.random.default_rng(311)
    days = (td - td[0]) // 24
    blocks = ((rng.integers(365, size=(1000, 53, 1)) + np.arange(7)) % 365).reshape(
        1000, -1
    )[:, :365]
    tw = np.stack([np.bincount(b, minlength=365)[days] for b in blocks]).astype(float)
    for label in masks:
        for h in (0, 6):
            for name in ["TP", "regional"]:
                a, c = np.array(results[label, h, name]).transpose(1, 0, 2)
                b, _ = np.array(results[label, h, "GNSS"]).transpose(1, 0, 2)
                den = tw @ c.T
                vals = ((tw @ (a - b).T) / np.where(den, den, np.nan)).mean(1)
                lo, hi = np.nanquantile(vals, [0.025, 0.975])
                rows.append(
                    dict(
                        event=label,
                        h=h,
                        model=name,
                        gnss=b.sum() / c.sum(),
                        score=a.sum() / c.sum(),
                        delta=(a - b).sum() / c.sum(),
                        lo=lo,
                        hi=hi,
                    )
                )
    df = pd.DataFrame(rows)
    print(df[df.h == 6].round(5).to_string(index=False))
    df.to_csv(dest / "event_ci.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(2):
        compare()
