"""Same station-time labels, five densities, trajectory interventions at fixed weights."""

from model import *
from blocks import summarise
from scipy.special import erf
import warnings

warnings.filterwarnings("ignore", message="Mean of empty slice")
allarms = ["base", *arms, "reverse", "turn", "stop"]
densities = [1, 2, 4, 6, 8]


def score(e, sd):
    u = e / sd
    crps = e * erf(u / np.sqrt(2)) + sd * (
        np.sqrt(2 / np.pi) * np.exp(-0.5 * u**2) - 1 / np.sqrt(np.pi)
    )
    rmse = np.sqrt(np.nanmean(e.astype(float) ** 2, axis=0))
    h = np.nanmean(rmse, axis=0)

    def avg(v):
        return np.nanmean(np.where(np.isfinite(u[..., 1:]), v[..., 1:], np.nan))

    return [
        *h,
        h[1:].mean(),
        avg(crps),
        avg(abs(u) < 1.644854),
        avg(3.289708 * sd),
        avg(0.5 * u * u + np.log(sd) + 0.5 * np.log(2 * np.pi)),
    ]


@t.inference_mode()
def assess():
    rows = []
    weights = []
    terrain = []
    t.backends.cuda.matmul.allow_tf32 = True
    sources = pd.read_csv(here / "weights.csv").set_index(["arm", "seed"]).sha
    for seed in [17, 42]:
        models = {}
        for arm in arms:
            net = Query(arm).cuda().eval()
            p = out / f"{arm}_{seed}.pt"
            assert sha(p) == sources.loc[(arm, seed)]
            net.load_state_dict(t.load(p, weights_only=True, map_location="cpu"))
            models[arm] = net
        for key in keys:
            grid, base, err = load(key, seed, False)
            for arm in allarms:
                if arm == "base":
                    e = err
                    s = base[:, 0, 7:14]
                else:
                    net = models.get(arm, models["ray"])
                    route = (
                        None
                        if arm in arms
                        else routes("fixed" if arm == "stop" else arm).cuda()
                    )
                    mu, s, att = [
                        t.cat(x)
                        for x in zip(
                            *(
                                net(g, b, route)
                                for g, b in zip(grid.split(1024), base.split(1024))
                            )
                        )
                    ]
                    e = err + mu
                    if arm == "ray":
                        for h in range(7):
                            z = att[:, h]
                            weights.append(
                                [
                                    seed,
                                    key,
                                    h,
                                    *z.mean(0).tolist(),
                                    -(z * z.clamp_min(1e-12).log())
                                    .sum(-1)
                                    .mean()
                                    .item(),
                                ]
                            )
                assert (
                    s.isfinite().all()
                    and (s > 0).all()
                    and t.equal(e.isfinite(), err.isfinite())
                )
                E = e.cpu().numpy().reshape(180, 223, 7)
                S = s.cpu().numpy().reshape(E.shape)
                np.save(out / f"e_{seed}_{key}_{arm}.npy", E)
                stats = score(E, S)
                rows.append([seed, key, int(key[-1]) * 10, arm, *stats])
                height = geo["dev"][:, 2] * 3000
                m = np.sqrt(np.nanmean(E.astype(float) ** 2, axis=0))
                for k, idx in [
                    ("low", height < 500),
                    ("mid", (height >= 500) & (height < 1500)),
                    ("high", height >= 1500),
                ]:
                    terrain.append(
                        [
                            seed,
                            key,
                            arm,
                            k,
                            np.nanmean(m[idx, 0]),
                            np.nanmean(m[idx, 1:]),
                        ]
                    )
            print(key, seed, flush=True)
    df = pd.DataFrame(
        rows,
        columns="seed layout density arm h0 h1 h2 h3 h4 h5 h6 future crps cov90 width nll".split(),
    )
    df.to_csv(here / "scores.csv", index=False, float_format="%.8f")
    print(
        df.groupby("arm")[["h0", "h1", "h6", "future", "crps", "cov90"]]
        .mean()
        .round(4)
        .to_string(),
        flush=True,
    )
    pd.DataFrame(
        weights,
        columns="seed layout lead still east ne north nw west sw south se entropy".split(),
    ).to_csv(here / "attention.csv", index=False)
    pd.DataFrame(terrain, columns="seed layout arm zone now future".split()).to_csv(
        here / "terrain.csv", index=False
    )


def paired():
    rows = []
    summaries = {}
    for d in densities:
        for arm in allarms:
            x = np.stack(
                [
                    np.load(out / f"e_{seed}_{key}_{arm}.npy")
                    for seed in (17, 42)
                    for key in keys
                    if key.endswith(f"0.{d}")
                ]
            )
            summaries[d, arm] = summarise(x.reshape(2, 3, 180, 223, 7))
    for d in [*densities, 0]:
        for a, b in [("ray", m) for m in allarms if m != "ray"] + [
            ("fixed", "base"),
            ("fixed", "local"),
            ("twist", "fixed"),
            ("uniform", "base"),
        ]:
            ds = [d] if d else densities
            v, tm, sp = [
                np.mean([summaries[k, a][i] - summaries[k, b][i] for k in ds], axis=0)
                for i in range(3)
            ]
            for j, h in enumerate(["now", "future", "h6"]):
                rows.append(
                    [
                        d * 10,
                        a,
                        b,
                        h,
                        *v[:, j],
                        v[:, j].mean(),
                        *np.quantile(tm[:, j], [0.025, 0.975]),
                        *np.quantile(sp[:, j], [0.025, 0.975]),
                    ]
                )
    pd.DataFrame(
        rows, columns="density arm ref lead seed17 seed42 delta tlo thi slo shi".split()
    ).to_csv(here / "pairs.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    assess()
    paired()
