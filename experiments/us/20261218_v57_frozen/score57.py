from law57 import *
from scipy.special import gammaln, ndtr, stdtr, beta
from scipy.stats import t

lock = here / "freeze.json"
source = root / "data_terminal_2020_zeroretrain"
target = source / "test_2020_targets.npy"
day = np.arange(366)
orig = day * 24 + day % 24
files = sorted(cache.glob("*.npz"))


def freeze():
    assert len(files) == 81
    for p in files:
        with np.load(p) as z:
            np.testing.assert_array_equal(z["orig"], orig + 438288)
            assert z["p"].shape == (366, 222, 7) and np.isfinite(z["p"]).all()
    record = {
        "design": "2020 daily UTC day index mod 24. 20% primary paired future station macro. Joint 95% coverage, area and NLL. No post-test fitting.",
        "hashes": {
            p.name: sha(p)
            for p in files
            + sorted(cache.glob("cnn*.pt"))
            + sorted(here.glob("*.py"))
            + [here / "laws.json"]
        },
    }
    if lock.exists():
        assert record == json.loads(lock.read_text())
    else:
        lock.write_text(json.dumps(record, indent=2))


def marginal(e, s, d, k, alpha):
    x = e / s / k
    if d:
        logp = (
            gammaln((d + 1) / 2)
            - gammaln(d / 2)
            - 0.5 * np.log(np.pi * d)
            - (d + 1) / 2 * np.log1p(x * x / d)
        )
        c = 2 * np.sqrt(d) / (d - 1) * beta(0.5, d - 0.5) / beta(0.5, d / 2) ** 2
        crps = (
            s
            * k
            * (x * (2 * stdtr(d, x) - 1) + 2 * (d + x * x) / (d - 1) * np.exp(logp) - c)
        )
        cutoff = t.ppf(0.95, d)
    else:
        logp = -0.5 * (np.log(2 * np.pi) + x * x)
        crps = s * (
            x * (2 * ndtr(x) - 1)
            + np.sqrt(2 / np.pi) * np.exp(-x * x / 2)
            - 1 / np.sqrt(np.pi)
        )
        cutoff = 1.644853627
    ok = np.isfinite(x)
    return [
        v[ok].mean()
        for v in (np.log(s * k) - logp, crps, abs(x) < cutoff, 2 * s * k * cutoff)
    ]


def main():
    freeze()
    assert (
        sha(target)
        == json.loads((source / "ready.json").read_bytes())["files"][target.name]
    )
    y = np.load(target)[:, :, 0][orig[:, None] + np.arange(7)].transpose(0, 2, 1)
    laws = json.loads((here / "laws.json").read_text())
    score = []
    joint = []
    single = []
    boot = {}
    weights = np.random.default_rng(57).multinomial(61, [1 / 61] * 61, 1000)

    def blocks(v):
        return v.reshape(61, 6, -1).sum(1)

    count = weights @ blocks(np.isfinite(y))
    count = np.where(count > 0, count, np.nan)
    for p in files:
        tag, layout, ratio = p.stem.rsplit("_", 2)
        arm, seed = tag.split("_") if "_" in tag else (tag, "0")
        density = int(float(ratio) * 100)
        z = np.load(p)
        e = z["p"].astype(float) - y
        h = np.nanmean(np.sqrt(np.nanmean(e**2, axis=0)), 0)
        key = [arm, seed, layout, density]
        score.append(key + [*h, h[1:].mean(), np.isfinite(y).any(0).sum(0).min()])
        if density == 20:
            rms = np.sqrt((weights @ blocks(np.nan_to_num(e) ** 2)) / count).reshape(
                -1, 222, 7
            )
            boot.setdefault(arm, []).append(np.nanmean(rms, 1))
        if arm == "control":
            for kind, v in pairs(z, e, "test"):
                for law, params in laws.items():
                    joint.append(key + [kind, law, v.shape[1], *evaluate(v, *params)])
            for law in ("normal", "student"):
                single.append(
                    key
                    + [
                        law,
                        *marginal(
                            e[..., 1:], z["s"][..., 1:].astype(float), *laws[law]
                        ),
                    ]
                )
    for filename, rows, cols in [
        ("scores", score, "h0 h1 h2 h3 h4 h5 h6 future min_stations"),
        ("joint", joint, "kind law n nll coverage area"),
        ("marginal", single, "law nll crps coverage width"),
    ]:
        df = pd.DataFrame(rows, columns=("arm seed layout density " + cols).split())
        df.to_csv(here / (filename + ".csv"), index=False)
    rows = []
    for a, b in [
        ("temporal", "base"),
        ("aux", "temporal"),
        ("graph", "aux"),
        ("joint", "graph"),
        ("control", "joint"),
        ("control", "base"),
        ("control", "cnn"),
        ("control", "idw"),
    ]:
        v = np.mean(boot[a], 0) - np.mean(boot[b], 0)
        for name, w in [
            ("now", v[:, 0]),
            ("future", v[:, 1:].mean(1)),
            ("h6", v[:, 6]),
        ]:
            rows.append([a, b, name, *np.percentile(w, [2.5, 50, 97.5])])
    pd.DataFrame(rows, columns="arm reference lead low median high".split()).to_csv(
        here / "paired.csv", index=False
    )


if __name__ == "__main__":
    main()
