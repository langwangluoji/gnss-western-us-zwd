"""Blockwise, matched east/west intervention at 40 percent. Locations held fixed."""

from factors import *

missing = "missing" in sys.argv
from scipy.optimize import linear_sum_assignment
from score import macro
from run import gd
import warnings

warnings.filterwarnings("ignore", message="Mean of empty slice")


@t.no_grad()
def evaluate(net, idx, query, mask):
    ids = gpu(idx)
    q = obs.d[gpu(query)]
    frames = gpu(orig).reshape(-1, 6)
    h = frames[0].clone()

    def pred():
        x = obs.read_history(h[:, None, None] - int(hours[0]), ids[:, None])
        # Keep current availability identical, never fill a missing observation.
        y = x[..., -6:]
        prior = x[..., -7:-6]
        if missing:
            y.masked_fill_(mask[None, :, None], float("nan"))
        else:
            y.copy_(
                t.where(mask[None, :, None] & prior.isfinite() & y.isfinite(), prior, y)
            )
        p, _, (s, r, f) = net(
            x,
            obs.g[ids].expand(len(h), -1, -1),
            q.expand(len(h), -1, -1),
            t.ones_like(x[..., 0], dtype=t.bool),
            h,
        )
        return p * 45 + 80

    stream = t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        for _ in range(3):
            pred()
    t.cuda.current_stream().wait_stream(stream)
    graph = t.cuda.CUDAGraph()
    with t.cuda.graph(graph):
        p = pred()
    a = []
    for frame in frames:
        h.copy_(frame)
        graph.replay()
        a.append(p.clone())
    t.testing.assert_close(a[-1], pred(), atol=0.001, rtol=1e-5)
    return t.cat(a).cpu().numpy()


def main():
    rows = []
    saved = []
    d = geom["dev"][:, :3] * [1000, 1000, 3000]
    bins = np.floor(d[:, 0] / 100).astype(int)
    for seed in (17, 42):
        net = joint.Model("joint").cuda().eval()
        path = joint.out / f"joint_{seed}" / "final.pt"
        assert sha(path) == manifest.loc[("joint", seed), "weights"]
        net.load_state_dict(t.load(path, map_location="cpu", weights_only=True))
        for key in sorted(k for k in layouts if k.endswith("_0.4")):
            idx = np.array(layouts[key])
            g = geom["train"][idx, :3] * [1000, 1000, 3000]
            src = np.load(cache / f"{seed}_{key}_0.npz")
            original = src["data"][:, :, 0, :7]
            results = np.full((3, *original.shape), np.nan)
            for band in np.unique(bins):
                query = np.where(bins == band)[0]
                dx = g[:, 0] - (band + 0.5) * 100
                west = np.where((dx <= -65) & (dx >= -265))[0]
                east = np.where((dx >= 65) & (dx <= 265))[0]
                if not len(west) * len(east):
                    continue
                xdiff = abs(dx[west, None] + dx[east])
                ydiff = abs(g[west, None, 1] - g[east, 1])
                zdiff = abs(g[west, None, 2] - g[east, 2])
                good = (xdiff <= 50) & (ydiff <= 60) & (zdiff <= 500)
                i, j = linear_sum_assignment(
                    np.where(good, xdiff + ydiff + zdiff / 10, 1e6)
                )
                keep = good[i, j]
                if not keep.any():
                    continue
                w = west[i[keep]]
                e = east[j[keep]]
                rows.append(
                    [
                        seed,
                        key,
                        band,
                        len(query),
                        len(w),
                        abs(dx[w]).mean(),
                        abs(dx[e]).mean(),
                        zdiff[i[keep], j[keep]].mean(),
                    ]
                )
                for k, which in enumerate([[], w, e]):
                    result = evaluate(
                        net, idx, query, gpu(np.isin(np.arange(len(idx)), which))
                    )
                    results[k][:, query] = result
            valid = np.isfinite(results[0])
            delta = results[0] - original
            # Grouped query sizes can change GPU matrix arithmetic.
            assert np.nanmean(abs(delta)) < 0.01 and np.nanmax(abs(delta)) < 0.4
            error = src["errors"][None] + results - original[None]
            saved.append(error)
            print(seed, key, valid[0, :, 0].sum(), np.nanmax(abs(delta)), flush=True)
    pd.DataFrame(
        rows, columns="seed layout band targets pairs west_km east_km dh_m".split()
    ).to_csv(here / "matching.csv", index=False)
    np.save(out / ("missing.npy" if missing else "freeze.npy"), np.stack(saved))


if __name__ == "__main__":
    main()
