"""Re-evaluate adaptive history lengths on the same three 20% layouts."""

from run45 import Candidate, t, np, tr, pd, here, out
from observations import (
    read_history,
    station_history,
    gpu,
    gd,
    g,
    d,
    z,
    future,
    hours,
    sp,
)
from report import bootstrap


@t.no_grad()
def replay(seed):
    net = Candidate("adaptive").cuda().eval()
    folder = out / f"adaptive_{seed}"
    net.load_state_dict(
        t.load(folder / "final.pt", weights_only=True, map_location="cpu")
    )
    ref = np.load(folder / "errors.npz")["errors"][1::3]
    weights = {"reference": [], "target": []}
    results = {
        k: [] for k in ["full", "ref168", "own168", "both168", "both72", "both24"]
    }
    for layout in tr.layouts[1::3]:
        ids = gpu(sp["layouts"][layout])
        for h in gpu(tr.orig).split(6):
            pos = h[:, None, None] - int(hours[0])
            x = read_history(pos, ids[:, None])
            own = station_history(gd, pos, gpu(np.arange(len(d)))[:, None])
            y = gd[pos + future].transpose(1, 3).squeeze(3)
            for k in results:
                refx = x.clone()
                target = own.clone()
                if k != "full":
                    n = int(k.lstrip("refownbth"))
                    if not k.startswith("own"):
                        refx[..., :-n] = float("nan")
                    if not k.startswith("ref"):
                        target[..., :-n] = float("nan")
                p = net(
                    refx,
                    g[ids].expand(len(h), -1, -1),
                    d.expand(len(h), -1, -1),
                    t.ones_like(x[:, :, 0], dtype=t.bool),
                    h,
                    target,
                )[0]
                results[k].append((p * 45 + 80 - y).cpu().numpy())
                if k == "full":
                    for role, w in [
                        ("reference", net.long.weights),
                        ("target", net.long.own_weights),
                    ]:
                        weights[role].append(w[w.sum(-1) > 0.99].cpu().numpy())
    data = {k: np.concatenate(v).reshape(ref.shape) for k, v in results.items()}
    np.testing.assert_allclose(data["full"], ref, atol=0.002)
    for k, w in weights.items():
        a = np.concatenate(w)
        yield_weights.append([seed, k, len(a), *a.mean(0, dtype=float)])
    for k, e in data.items():
        h = tr.macro(e)
        rows.append([seed, k, h[0], h[1:].mean(), h[6]])
        blocks.setdefault(k, []).append(bootstrap(e))
    print("replayed", seed, flush=True)


if __name__ == "__main__":
    rows = []
    blocks = {}
    yield_weights = []
    for s in [17, 42]:
        replay(s)
    pd.DataFrame(rows, columns="seed input h0 mean1_6 h6".split()).to_csv(
        here / "memory.csv", index=False
    )
    pd.DataFrame(
        yield_weights, columns="seed role records w24 w72 w168 w336".split()
    ).to_csv(here / "weights.csv", index=False)
    pairs = []
    for k, v in blocks.items():
        x = np.mean(np.array(v) - np.array(blocks["full"]), 0)[:, 1]
        pairs.append([k, x[0], *np.quantile(x[1:], [0.025, 0.975])])
    pd.DataFrame(pairs, columns="input diff lo hi".split()).to_csv(
        here / "truncation.csv", index=False
    )
