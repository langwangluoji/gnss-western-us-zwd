"""Full 2019 development replay and fixed-weight motion controls."""

from flow56 import *
from run import gd, future
from scipy.special import erf
import warnings

warnings.filterwarnings("ignore", message="Mean of empty slice")
layouts = {**sp["layouts"], **extra}
archive = pd.read_csv(here.parent / "20261217_v49_field_memory/archive.csv").set_index(
    ["seed", "layout"]
)
methods = ["base", *arms, "halt", "reverse"]
assert len(layouts) == 15 and orig.min() >= 429528 and orig.max() + 6 < 438288


@t.inference_mode()
def infer(net, ids):
    batches = gpu(orig).reshape(-1, 6)
    h = batches[0].clone()
    idx = gpu(ids)
    g = obs.g[idx].expand(6, -1, -1)
    q = obs.d.expand(6, -1, -1)
    active = t.ones(6, len(ids), device="cuda", dtype=t.bool)

    def call():
        x = obs.read_history(h[:, None, None] - int(hours[0]), idx[:, None])
        p, _, (s, r, f) = net(x, g, q, active, h)
        disp = (
            net.exchange.displacement
            if hasattr(net, "exchange")
            else t.zeros_like(x[..., 0])
        )
        return p * 45 + 80, s, disp, f[:, :, ::6], r[..., 1:].prod(-1)

    stream = t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        for _ in range(3):
            call()
    t.cuda.current_stream().wait_stream(stream)
    graph = t.cuda.CUDAGraph()
    with t.cuda.graph(graph):
        batch = call()
    outputs = [t.empty((len(batches), *a.shape), device="cuda") for a in batch]
    for i, b in enumerate(batches):
        h.copy_(b)
        graph.replay()
        for a, r in zip(outputs, batch):
            a[i].copy_(r)
    for a, z in zip(outputs, call()):
        t.testing.assert_close(a[-1], z, atol=0.001, rtol=1e-5)
    return [a.flatten(0, 1).cpu().numpy() for a in outputs]


def replay(seed, arm):
    folder = out / f"{arm}_{seed}"
    net = Model(arm, seed).cuda().eval()
    net.load_state_dict(
        t.load(folder / "final.pt", weights_only=True, map_location="cpu")
    )
    for method in (["mobile", "halt", "reverse"] if arm == "mobile" else [arm]):
        if arm == "mobile":
            net.exchange.sign = {"mobile": 1.0, "halt": 0.0, "reverse": -1.0}[method]
        start = time.monotonic()
        for name, ids in sorted(layouts.items()):
            dest = out / f"{method}_{seed}_{name}.npz"
            if dest.exists():
                continue
            assert set(ids) <= set(sp["fit"])
            p, s, m, f, memory = infer(net, ids)
            assert np.isfinite(p).all() and np.isfinite(s).all() and (s > 0).all()
            if method in ("static", "halt", "graph"):
                assert m.max() == 0
            if method == "mobile":
                assert 0 < m.mean() and m.max() <= 360.01
            tmp = dest.with_suffix(".tmp.npz")
            np.savez(
                tmp, f=f, memory=memory, p=p, s=s, disp=np.quantile(m, [0.1, 0.5, 0.9])
            )
            tmp.replace(dest)
        print(seed, method, "elapsed", time.monotonic() - start, flush=True)


def ellipses(method, seed, name, e, s, f, memory):
    xy = obs.d[:, :2].cpu().numpy() * 1000
    km = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    i, j = np.where((km > 0) & (km <= 150))
    same = np.arange(len(xy))
    for kind, a, b, h in [
        ("time", same, same, 0),
        ("cross", i, j, 0),
        ("space", i[i < j], j[i < j], 6),
    ]:
        u, v = f[:, a, h // 6], f[:, b, 1]
        rho = (u * v).sum(-1)
        if kind == "time":
            local = lambda x: np.sqrt(np.maximum(0.09, 1 - (x * x).sum(-1)))
            rho += local(u) * local(v) * memory
        assert np.max(abs(rho)) < 1
        sa, sb = s[:, a, h], s[:, b, 6]
        x, y = e[:, a, h] / sa, e[:, b, 6] / sb
        ok = np.isfinite(x + y)
        det = 1 - rho * rho
        q = (x * x + y * y - 2 * rho * x * y) / det
        area = np.pi * 5.99146455 * sa * sb * np.sqrt(det)
        correction = 0.5 * (q - x * x - y * y + np.log(det))
        nll = np.log(2 * np.pi * sa * sb) + 0.5 * (x * x + y * y) + correction
        yield dict(
            arm=method,
            seed=seed,
            layout=name,
            density=int(name[-1]) * 10,
            kind=kind,
            n=ok.sum(),
            nll=nll[ok].mean(),
            copula=correction[ok].mean(),
            coverage=(q[ok] <= 5.99146455).mean(),
            area=area[ok].mean(),
        )


def collect():
    labels = (
        gd[gpu(orig)[:, None, None] - int(hours[0]) + future]
        .transpose(1, 3)
        .squeeze(3)
        .cpu()
        .numpy()
    )
    assert labels.shape == (180, 223, 7)
    rows = []
    joint_rows = []
    manifest = []
    trace = []
    for seed in [17, 42]:
        for arm in arms:
            folder = out / f"{arm}_{seed}"
            manifest.append(
                [seed, arm, sha(folder / "final.pt"), (folder / "done").read_text()]
            )
            trace.extend(
                [json.loads(s) for s in (folder / "log.jsonl").read_text().splitlines()]
            )
        for name in sorted(layouts):
            src = root / "v49_memory/archive" / f"{seed}_{name}_0.npz"
            assert sha(src) == archive.loc[(seed, name), "dev_sha"]
            ref = np.load(src)
            np.testing.assert_array_equal(orig, ref["ends"])
            pred = ref["data"][:, :, 0, :7]
            np.testing.assert_allclose(pred - labels, ref["errors"], atol=0.001)
            for method in methods:
                if method == "base":
                    p, s, m = pred, ref["data"][:, :, 0, 7:14], np.zeros(3)
                else:
                    with np.load(out / f"{method}_{seed}_{name}.npz") as z:
                        p, s, m = z["p"], z["s"], z["disp"]
                        joint_rows.extend(
                            ellipses(
                                method, seed, name, p - labels, s, z["f"], z["memory"]
                            )
                        )
                e = p - labels
                assert np.array_equal(np.isfinite(e), np.isfinite(ref["errors"]))
                np.save(out / f"e_{method}_{seed}_{name}.npy", e)
                h = np.nanmean(
                    np.sqrt(np.nanmean(e.astype(float) ** 2, axis=0)), axis=0
                )
                u = e[:, :, 1:] / s[:, :, 1:]
                c = e[:, :, 1:] * erf(u / np.sqrt(2)) + s[:, :, 1:] * (
                    np.sqrt(2 / np.pi) * np.exp(-0.5 * u**2) - 1 / np.sqrt(np.pi)
                )
                rows.append(
                    [
                        method,
                        seed,
                        name,
                        int(name[-1]) * 10,
                        *h,
                        h[1:].mean(),
                        np.nanmean(c),
                        np.nanmean(np.where(np.isfinite(u), abs(u) < 1.644854, np.nan)),
                        *m,
                    ]
                )
    pd.DataFrame(joint_rows).to_csv(here / "ellipses.csv", index=False)
    for fn, z, col in [
        (
            "scores",
            rows,
            "arm seed layout density h0 h1 h2 h3 h4 h5 h6 future crps cov90 km10 km50 km90",
        ),
        ("manifest", manifest, "seed arm weights source"),
        ("training", trace, "arm seed step sampled_loss sampled_norm seconds"),
    ]:
        df = pd.DataFrame(z, columns=col.split())
        df.to_csv(here / f"{fn}.csv", index=False, float_format="%.8f")
        if fn == "scores":
            print(
                df.groupby("arm")[
                    ["h0", "h1", "future", "h6", "crps", "cov90", "km50"]
                ].mean(),
                flush=True,
            )


if __name__ == "__main__":
    for seed in [17, 42]:
        for arm in arms:
            folder = out / f"{arm}_{seed}"
            if "--watch" in sys.argv:
                until = time.monotonic() + 1200
                while not (folder / "done").exists():
                    assert time.monotonic() < until
                    time.sleep(10)
            assert (folder / "done").exists()
            replay(seed, arm)
            t.cuda.empty_cache()
    collect()
