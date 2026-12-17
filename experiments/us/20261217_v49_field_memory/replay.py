"""Use archived-model outputs at 12 issue ages. No fitting on development residuals."""

from memory import joint, sp, extra, obs, t, np, ev, tr, gpu, here, out
from density import groups
import pandas as pd
from score import macro
from model import links, gather, normalize
from run import hours, orig
import hashlib

ages = np.array([0, 1, 2, 3, 6, 12, 24, 48, 72, 96, 120, 144, 168])
layouts = {**sp["layouts"], **extra}
cal = np.array(sp["calibration"])
assert len(cal) == 120 and not set(groups[cal]) & set(groups[sp["fit"]])
cache = out / "archive"
cache.mkdir(exist_ok=True)
manifest = pd.read_csv(joint.here / "manifest.csv").set_index(["arm", "seed"])


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


@t.no_grad()
def generate(net, seed, key, fit):
    loc = cache / f"{seed}_{key}_{int(fit)}.npz"
    if loc.exists():
        return
    j = sorted(layouts).index(key)
    ends = np.linspace(hours[0] + 510, 429520, 1800, dtype=int)[j::15] if fit else orig
    ticks = ends[:, None] - ages
    assert ticks.min() >= hours[336] and ticks.max() + 6 < (429528 if fit else 438288)
    assert set(layouts[key]) <= set(sp["fit"])
    q = obs.g[cal] if fit else obs.d
    ids = gpu(layouts[key])
    g = obs.g[ids]
    idx, e, valid, xy = links(
        g[None], q[None], t.ones_like(g[None, :, 0], dtype=t.bool), 16
    )
    a = normalize(-xy.norm(dim=-1) / 50 - e[..., 2].abs(), valid)
    elevation = (e[..., 2] * 0.5).clamp(-1, 1).exp()

    def infer(h):
        x = obs.read_history(h[:, None, None] - int(hours[0]), ids[:, None])
        p, _, (s, _, _) = net(
            x,
            g.expand(len(h), -1, -1),
            q.expand(len(h), -1, -1),
            t.ones_like(x[..., 0], dtype=t.bool),
            h,
        )
        z = x[:, :, -1][:, idx[0]] * elevation
        w = a * z.isfinite()
        w = w / w.sum(-1, keepdim=True).clamp_min(1e-7)
        residual = (z.nan_to_num() - (w * z.nan_to_num()).sum(-1, keepdim=True)) * w
        contrasts = (residual[..., None] * e[..., :2]).sum(-2)
        return t.cat([p * 45 + 80, s, contrasts], -1)

    # Keep the batch shape and origin order used in the reference evaluation.
    timeline = gpu(ticks.T.copy().ravel()).reshape(-1, 6)
    h = timeline[0].clone()
    stream = t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        for _ in range(3):
            infer(h)
    t.cuda.current_stream().wait_stream(stream)
    graph = t.cuda.CUDAGraph()
    with t.cuda.graph(graph):
        result = infer(h)
    data = t.empty((len(timeline), *result.shape), device="cuda")
    for i, b in enumerate(timeline):
        h.copy_(b)
        graph.replay()
        data[i].copy_(result)
    t.testing.assert_close(data[-1], infer(h), atol=0.001, rtol=1e-5)
    data = data.reshape(len(ages), len(ends), len(q), -1).permute(1, 2, 0, 3)
    assert data.isfinite().all()
    y = obs.z[:, cal] if fit else ev.gd
    error = data[:, :, 0, :7] - y[
        gpu(ends)[:, None, None] - int(hours[0]) + ev.future
    ].transpose(1, 3).squeeze(3)
    if not fit:
        folder = joint.out / f"joint_{seed}"
        if key in extra:
            folder = folder / "dense"
        ref = np.load(folder / "errors.npz")
        np.testing.assert_allclose(
            error.cpu().numpy(),
            ref["errors"][list(ref["layouts"]).index(key)],
            atol=0.001,
        )
    np.savez(
        loc.with_suffix(".temp.npz"),
        data=data.cpu().numpy(),
        errors=error.cpu().numpy(),
        ends=ends,
    )
    loc.with_suffix(".temp.npz").replace(loc)


def features(data, mode):
    now = data[:, :, 0]
    past = data[:, :, 1:]
    # A prior one-hour forecast is aligned with the current valid time.
    if mode == "means":
        return now[..., :7]
    if mode == "scales":
        return now[..., :14]
    if mode == "contrasts":
        return t.cat([now[..., :7], now[..., 14:]], -1)
    base = [now[..., :14], now[..., 14:], now[..., 6:7] - now[..., :1]]
    if mode != "current":
        base.extend([past[:, :, 0, :2] - now[..., :1], past[:, :, 0, 7:9]])
    if mode in ("memory", "spatial"):
        base.extend(
            [
                past[..., 0] - now[..., :1],
                past[..., 1] - past[..., 0],
                past[..., 7],
                past[..., 8],
            ]
        )
    if mode == "spatial":
        base.append(past[..., 14:].flatten(2))
    return t.cat(base, -1)


def evaluate():
    rows = []
    for seed in (17, 42):
        train = []
        for fit in [True, False]:
            for key in sorted(layouts):
                a = np.load(cache / f"{seed}_{key}_{int(fit)}.npz")
                x, y = gpu(a["data"]), gpu(a["errors"])
                if fit:
                    train.append((x, y))
                    continue
                assert np.array_equal(a["ends"], orig)
                # Apply the fixed fit to all rows before scoring.
                for mode in ["base", *models]:
                    e = y
                    if mode != "base":
                        center, scale, beta = models[mode]
                        z = (features(x, mode).double() - center) / scale
                        delta = t.cat([z, t.ones_like(z[..., :1])], -1) @ beta
                        e = y.double() - delta
                    result[mode].append(e.cpu().numpy())
            if fit:
                models = {}
                x, y = [t.cat(items) for items in zip(*train)]
                y = y.flatten(0, 1).double()
                for mode in [
                    "means",
                    "scales",
                    "contrasts",
                    "current",
                    "last",
                    "memory",
                    "spatial",
                ]:
                    z = features(x, mode).flatten(0, 1).double()
                    center, scale = z.mean(0), z.std(0).clamp_min(1e-6)
                    z = t.cat([(z - center) / scale, t.ones_like(z[:, :1])], 1)
                    weights = []
                    for k in range(7):
                        m = y[:, k].isfinite()
                        b = z[m]
                        gram = b.T @ b
                        penalty = t.eye(len(gram), device="cuda") * len(b) * 0.01
                        penalty[-1, -1] = 0
                        weights.append(t.linalg.solve(gram + penalty, b.T @ y[m, k]))
                    models[mode] = center, scale, t.stack(weights, 1)
                center, scale, beta = models["scales"]
                np.savez(
                    cache / f"linear_{seed}.npz",
                    center=center.cpu().numpy(),
                    scale=scale.cpu().numpy(),
                    beta=beta.cpu().numpy(),
                )
                result = {k: [] for k in ["base", *models]}
        for mode, arr in result.items():
            errors = np.stack(arr)
            np.save(cache / f"{mode}_{seed}.npy", errors)
            for i, pct in enumerate([10, 20, 40, 60, 80]):
                h = macro(errors[i::5])
                rows.append([seed, mode, pct, *h, h[1:].mean()])
    df = pd.DataFrame(
        rows, columns="seed mode percent h0 h1 h2 h3 h4 h5 h6 mean1_6".split()
    )
    df.to_csv(here / "replay.csv", index=False)
    print(df.groupby("mode").mean())


if __name__ == "__main__":
    for seed in (17, 42):
        path = joint.out / f"joint_{seed}" / "final.pt"
        assert sha(path) == manifest.loc[("joint", seed), "weights"]
        net = joint.Model("joint").cuda().eval()
        net.load_state_dict(t.load(path, map_location="cpu", weights_only=True))
        for key in sorted(layouts):
            for fit in [True, False]:
                generate(net, seed, key, fit)
            print(seed, key, flush=True)
    evaluate()
    rows = []
    for seed in (17, 42):
        pars = np.load(cache / f"linear_{seed}.npz")
        expected = np.load(cache / f"scales_{seed}.npy")
        for i, key in enumerate(sorted(layouts)):
            p = cache / f"{seed}_{key}_0.npz"
            item = np.load(p)
            x = item["data"][:, :, 0, :14]
            z = (x - pars["center"]) / pars["scale"]
            delta = z @ pars["beta"][:-1] + pars["beta"][-1]
            np.testing.assert_allclose(item["errors"] - delta, expected[i], atol=1e-6)
            rows.append(
                [
                    seed,
                    key,
                    sha(cache / f"{seed}_{key}_1.npz"),
                    sha(p),
                    sha(cache / f"linear_{seed}.npz"),
                ]
            )
    pd.DataFrame(rows, columns="seed layout fit_sha dev_sha linear_sha".split()).to_csv(
        here / "archive.csv", index=False
    )
