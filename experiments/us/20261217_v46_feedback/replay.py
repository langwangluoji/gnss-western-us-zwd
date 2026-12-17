"""Cross-issue replay. Never read target ZWD until the scoring line."""

import sys, hashlib
from pathlib import Path

here = Path(__file__).resolve().parent
prev = here.parent / "20261216_v45_temporal"
sys.path.insert(0, str(prev))
from run45 import Candidate, t, np, tr, pd, out
from observations import read_history, gpu, gd, g, d, future, hours, sp
from report import bootstrap
from evaluation import crps

assert min(tr.orig) >= 429528 and max(tr.orig) + 6 < 438288
manifest = pd.read_csv(prev / "manifest.csv")
rows = []
blocks = {}


@t.no_grad()
def replay(seed):
    folder = out / f"adaptive_{seed}"
    weights = folder / "final.pt"
    assert (
        hashlib.sha256(weights.read_bytes()).hexdigest()
        == manifest[
            (manifest.model == "adaptive") & (manifest.seed == seed)
        ].weights.item()
    )
    net = Candidate("adaptive").cuda().eval()
    net.load_state_dict(t.load(weights, weights_only=True, map_location="cpu"))
    results = {}
    for layout in tr.layouts[1::3]:
        ids = gpu(sp["layouts"][layout])
        assert np.isin(sp["layouts"][layout], sp["fit"]).all()
        for h in gpu(tr.orig).split(6):
            blank = g.new_full((len(h), len(d), 336), float("nan"))

            def predict(hour, own):
                pos = hour[:, None, None] - int(hours[0])
                x = read_history(pos, ids[:, None])
                p, _, (s, _, _) = net(
                    x,
                    g[ids].expand(len(h), -1, -1),
                    d.expand(len(h), -1, -1),
                    t.ones_like(x[:, :, 0], dtype=t.bool),
                    hour,
                    own,
                )
                return p * 45 + 80, s

            def push(a, v):
                return t.cat([a[..., 1:], v[..., None]], -1)

            state = blank
            for back in range(24, 0, -1):
                p, _ = predict(h - back, state)
                state = push(state, p[..., 0])
            now, s = predict(h, blank)
            last, _ = predict(h - 1, blank)
            # Prior at h from h-1 aligned to the same valid hour, up to lead 5.
            mean = now.clone()
            mean[..., :6] = 0.75 * now[..., :6] + 0.25 * last[..., 1:]
            preds = {
                "blank": (now, s),
                "last_h0": predict(h, push(blank, last[..., 0])),
                "loop24": predict(h, state),
                "blend": (mean, None),
            }
            y = gd[h[:, None, None] - int(hours[0]) + future].transpose(1, 3).squeeze(3)
            for k, (mu, sd) in preds.items():
                assert mu.isfinite().all()
                err = mu - y
                vals = [err]
                if sd is not None:
                    vals.extend(
                        [
                            crps(err, sd),
                            t.where(
                                err.isfinite(),
                                (err.abs() < 1.644854 * sd).float(),
                                float("nan"),
                            ),
                            sd.masked_fill(~err.isfinite(), float("nan")) * 3.289708,
                        ]
                    )
                results.setdefault(k, []).append(t.stack(vals, -1).cpu().numpy())
        print(seed, layout, flush=True)
    for k, v in results.items():
        a = np.concatenate(v).reshape(3, 180, len(d), 7, -1)
        e = a[..., 0]
        assert np.array_equal(
            np.isfinite(e), np.isfinite(np.load(folder / "errors.npz")["errors"][1::3])
        )
        h = tr.macro(e)
        blocks.setdefault(k, []).append(bootstrap(e))
        rows.append(
            [
                k,
                seed,
                *h,
                h[1:].mean(),
                *(
                    [
                        np.nanmean(a[..., j], axis=(0, 1, 2))[i]
                        for i in (0, 6)
                        for j in (1, 2, 3)
                    ]
                    if k != "blend"
                    else [np.nan] * 6
                ),
            ]
        )


for s in [17, 42]:
    replay(s)
df = pd.DataFrame(
    rows,
    columns="arm seed h0 h1 h2 h3 h4 h5 h6 mean1_6 crps0 cov0 width0 crps6 cov6 width6".split(),
)
df.to_csv(here / "scores.csv", index=False)
print(df.groupby("arm").mean().round(4).to_string())
pairs = []
for k, v in blocks.items():
    if k == "blank":
        continue
    diff = np.mean(np.array(v) - np.array(blocks["blank"]), 0)
    for j, key in enumerate(["h0", "mean1_6", "h6"]):
        pairs.append([k, key, diff[0, j], *np.quantile(diff[1:, j], [0.025, 0.975])])
pd.DataFrame(pairs, columns="arm metric diff lower upper".split()).to_csv(
    here / "pairs.csv", index=False
)
