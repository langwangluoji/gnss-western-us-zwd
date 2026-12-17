from state import Update, t, arms
import sys, hashlib, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import ndtr

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "20261216_v40_evolution"))
from report import root, macro, bootstrap

out = root / "v47_state_final"
t.set_num_threads(2)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def score(e, s):
    h = macro(e)
    vals = [*h, h[1:].mean()]
    for j in (0, 6):
        m = np.isfinite(e[..., j])
        err = e[..., j][m].astype(float)
        u = s[..., j][m].astype(float)
        z = err / u
        crps = err * (2 * ndtr(z) - 1) + u * (
            np.sqrt(2 / np.pi) * np.exp(-z * z / 2) - 1 / np.sqrt(np.pi)
        )
        vals.extend(
            [crps.mean(), (abs(z) <= 1.644854).mean(), 3.289708 * u.mean(), err.mean()]
        )
    return vals


def save(rows, header, file):
    a = pd.DataFrame(rows, columns=header.split())
    a.to_csv(here / file, index=False, float_format="%.7f")
    return a


metrics = "h0 h1 h2 h3 h4 h5 h6 mean1_6 crps0 cov0 width0 bias0 crps6 cov6 width6 bias6"


@t.no_grad()
def assess():
    rows = []
    stress = []
    manifest = []
    blocks = {}
    diagnostics = []
    for seed in [17, 42]:
        models = {}
        for arm in arms:
            folder = out / f"{arm}_{seed}"
            net = Update(arm).cuda().eval()
            net.load_state_dict(
                t.load(folder / "final.pt", weights_only=True, map_location="cpu")
            )
            models[arm] = net
            assert len(json.loads((folder / "log.json").read_text())) == 16
            manifest.append(
                [arm, seed, sha(folder / "final.pt"), sha(folder / "log.json")]
            )
        for stage, pct in [("dev", p) for p in [10, 20, 40, 60, 80]] + [("stress", 20)]:
            results = {}
            raw = []
            for layout in range(20261210, 20261213):
                a = np.load(out / f"{stage}_{seed}_{layout}_{pct/100}.npz")
                x = a["x"]
                y = a["y"][:, -1]
                assert np.isfinite(x).all()
                last = x[:, -1]
                raw.append(
                    np.stack(
                        [
                            last[..., 15],
                            last[..., 15] + last[..., 22],
                            last[..., 16],
                            last[..., 16] * np.sqrt(1 - last[..., 23]),
                            y[..., 0],
                        ],
                        -1,
                    )
                )

                def add(arm, step, mu, s):
                    assert (
                        np.isfinite(mu).all() and np.isfinite(s).all() and (s > 0).all()
                    )
                    results.setdefault((arm, step), []).append(
                        np.stack([mu - y, s], -1)
                    )

                add("base", 0, last[..., :7], last[..., 7:14])
                for arm, net in models.items():
                    for length in ([1, 6, 24, 72, 168] if stage == "stress" else [24]):
                        if (
                            length > 1
                            and arm in ("instant", "direct")
                            and stage == "stress"
                        ):
                            continue
                        b = x[:, -length:].transpose(0, 2, 1, 3).reshape(-1, length, 29)
                        pred = []
                        for i in range(0, len(b), 4096):
                            mu, s = net(t.as_tensor(b[i : i + 4096], device="cuda"))
                            pred.append(
                                t.stack([mu[:, -1], s[:, -1]], -1).cpu().numpy()
                            )
                        v = np.concatenate(pred).reshape(*y.shape, 2)
                        add(arm, length, v[..., 0], v[..., 1])
            if stage == "dev":
                v = np.stack(raw)
                for k, tag in enumerate(["prior_h1", "analytic_update"]):
                    e = v[..., k] - v[..., 4]
                    mask = np.isfinite(e)
                    sd = v[..., k + 2]
                    diagnostics.append(
                        [
                            seed,
                            pct,
                            tag,
                            macro(e),
                            (abs(e[mask]) <= 1.644854 * sd[mask]).mean(),
                            3.289708 * sd[mask].mean(),
                        ]
                    )
            for (arm, length), values in results.items():
                a = np.stack(values)
                e, s = a[..., 0], a[..., 1]
                if stage == "dev":
                    rows.append([arm, seed, pct, *score(e, s)])
                    blocks.setdefault((arm, seed), []).append(bootstrap(e))
                else:
                    stress.append([arm, seed, length, *score(e, s)])
            print(seed, stage, pct, flush=True)
    save(manifest, "arm seed weights log", "manifest.csv")
    save(diagnostics, "seed percent arm h0 cov0 width0", "analytic.csv")
    df = save(rows, "arm seed percent " + metrics, "scores.csv")
    save(stress, "arm seed steps " + metrics, "stress.csv")
    summary = (
        df.drop(columns=["seed", "percent"])
        .groupby("arm")
        .mean()
        .sort_values("mean1_6")
    )
    print(summary.round(5).to_string())
    summary.to_csv(here / "summary.csv", float_format="%.7f")
    pairs = []
    for a in arms:
        for b in ["base", "direct", "state", "graph", "instant"]:
            if a == b:
                continue
            delta = np.stack(
                [np.mean(blocks[a, s], 0) - np.mean(blocks[b, s], 0) for s in [17, 42]]
            )
            for j, key in enumerate(["h0", "mean1_6", "h6", "delta6"]):
                u = delta[:, :, j].mean(0)
                pairs.append(
                    [
                        a,
                        b,
                        key,
                        *delta[:, 0, j],
                        u[0],
                        *np.quantile(u[1:], [0.025, 0.975]),
                    ]
                )
    save(pairs, "arm ref metric seed17 seed42 diff lower upper", "pairs.csv")


if __name__ == "__main__":
    assess()
