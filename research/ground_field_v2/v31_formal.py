"""Single-GPU paired v3.1 layout cross-validation. Run in an isolated release."""

from research.ground_field_v2.v31_terrain import *
from gnss_field.ground_field.v3 import GraphDataset, StationGraphField
from research.ground_field_v2.v31_calibration import cut
import json, hashlib, time
from pathlib import Path

arms = [-1, -2, 0, 3, 10, 14]
design = np.load(cache / "formal_design.npz")
clock = design["origins"]


def validate():
    digest = hashlib.sha256(
        b"".join(np.asarray(design[k], dtype="<i8").tobytes() for k in design.files)
    ).hexdigest()
    assert digest == "7b200f24262170e79f75eb7cfd741387dfd18b67734e5d9c959ad91e764a5b91"
    assert len(clock) == 360 and min(clock) >= hours[0] + 719 and max(clock) + 6 < cut
    for n in range(6):
        q = design[f"q_{n}"]
        c = design[f"c_{n}_363"]
        for count in [91, 182, 363]:
            assert np.array_equal(c[:count], design[f"c_{n}_{count}"])
        ids = np.r_[q, c]
        assert (
            len(q) == 528
            and set(ids) <= set(split["fit"])
            and len(np.unique(groups[ids])) == len(ids)
        )


def layout(n):
    ls = []
    for count in [91, 182, 363]:
        k = f"c_{n}_{count}"
        layouts[k] = design[k].tolist()
        ls.append(k)
    return ls, design[f"q_{n}"]


def save(obj, file):
    tmp = file.with_suffix(".part")
    torch.save(obj, tmp)
    tmp.replace(file)


@torch.inference_mode()
def residuals(seed, root, test):
    a = cfg["normalization"]
    ds = GraphDataset(
        data,
        split["fit"],
        a["mean"][:1],
        a["std"][:1],
        device="cuda",
        calibration=cal,
        paired_layout=True,
    )
    net = StationGraphField(ds.mean, ds.std, adaptive_time=False).cuda().eval()
    net.load_state_dict(
        torch.load(folder(seed) / "best.pt", map_location="cpu", weights_only=True)
    )
    for n in range(2 if test else 6):
        ls, q = layout(n)
        for k in ls:
            fn = root / (k + ".npy")
            if fn.exists():
                continue
            rows = []
            for idx, t in enumerate(clock[:2] if test else clock):
                o, r, y, m = ds.batch(int(t), layouts[k], q, "train")
                mu = net(o, r).mean
                assert torch.isfinite(mu).all()
                rows.append(
                    ((mu - y) * ds.std[0])
                    .masked_fill(~m, float("nan"))[0]
                    .cpu()
                    .numpy()
                )
                if idx % 90 == 0:
                    print("forward", seed, k, idx + 1, flush=True)
            with fn.with_suffix(".tmp").open("wb") as f:
                np.save(f, np.stack(rows))
            fn.with_suffix(".tmp").replace(fn)


def block(n, root, test):
    ls, q = layout(n)
    geo0 = geo["train"][q]
    e = np.stack([np.load(root / (k + ".npy")) for k in ls])
    p = pack(ls, geo0, clock[:2] if test else clock)
    i, j, d = pairs(geo0, 50)
    # Sample valid endpoint pairs via rejection, preserving record-level weighting.
    return p, e, i, j, d


def train(seed, blocks, hold, arm, test):
    torch.manual_seed(314)
    rng = np.random.default_rng(314 + hold)
    net = Head(arm).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    use = [n for n in range(len(blocks)) if n != hold]
    for step in range(3 if test else len(use) * 650):
        p, e, i, j, d = blocks[use[step % len(use)]]

        def draw(n, paired):
            result = []
            for _ in range(20):
                a, b, k, h = (
                    rng.integers(sz, size=n * 2)
                    for sz in (3, e.shape[1], len(i) if paired else e.shape[2], 7)
                )
                y = e[a, b, i[k], h] - e[a, b, j[k], h] if paired else e[a, b, k, h]
                result.append(np.stack([a, b, k, h])[:, np.isfinite(y)])
                if sum(m.shape[1] for m in result) >= n:
                    return np.concatenate(result, 1)[:, :n]
            raise ValueError("No valid samples")

        ix = tuple(draw(768, False))
        a, b, k, h = draw(768, True)
        ixall = tuple(
            torch.as_tensor(np.r_[v, r, s], device=device)
            for v, r, s in zip(ix, (a, b, i[k], h), (a, b, j[k], h))
        )
        amp, _, factor = net(p, ixall)
        m, u, v = amp.chunk(3)
        _, f1, f2 = factor.chunk(3)
        cov = (u[:, :4] * v[:, :4] * kernel(tensor(d[k]), f1, f2)).sum(1)

        def loss(y, var):
            var = var.clamp_min(0.01)
            return (var.log() + tensor(y).square() / var).mean()

        obj = loss(e[ix], m.square().sum(1)) + loss(
            e[a, b, i[k], h] - e[a, b, j[k], h],
            (u.square() + v.square()).sum(1) - 2 * cov,
        )
        opt.zero_grad()
        obj.backward()
        opt.step()
        if step % 650 == 0:
            print(
                "training", seed, hold, arm, step + 1, float(obj.detach()), flush=True
            )
    assert torch.isfinite(obj)
    return net.eval()


def score(net, p, e, i, j, d):
    out = infer(net, p, e.shape)
    var = np.sum(out[..., :5] ** 2, axis=-1)
    rows = []
    for radius in (0, 10, 50):
        if radius:
            keep = d < radius
            u, v = i[keep], j[keep]
            err = e[:, :, u] - e[:, :, v]
            a, b = out[..., 8][:, :, u], out[..., 8][:, :, v]
            r = (a * a + b * b) / 2
            cov = sum(
                out[..., m][:, :, u]
                * out[..., m][:, :, v]
                * a
                * b
                / r
                * np.exp(-d[keep, None] / (ell * np.sqrt(r)))
                for m, ell in enumerate(ranges)
            )
            sd = np.sqrt((var[:, :, u] + var[:, :, v] - 2 * cov).clip(0.0001))
        else:
            err = e
            sd = np.sqrt(var)
        for density in range(3):
            x = err[density]
            s = sd[density]
            assert np.isfinite(s).all()
            rows.append(
                dict(
                    radius=radius,
                    density=[10, 20, 40][density],
                    crps=np.nanmean(crps(x, s), axis=(0, 1)).tolist(),
                    coverage=np.nanmean(
                        np.where(np.isfinite(x), abs(x) <= 1.644854 * s, np.nan),
                        axis=(0, 1),
                    ).tolist(),
                )
            )
    return rows


def main(seed, test):
    validate()
    assert seed in seeds
    root = cache / ("local_check" if test else "formal") / str(seed)
    root.mkdir(parents=True, exist_ok=True)
    print("v31 start", seed, torch.cuda.get_device_name(0), flush=True)
    residuals(seed, root, test)
    blocks = [block(n, root, test) for n in range(2 if test else 6)]
    for hold in range(1 if test else 6):
        for arm in arms:
            fn = root / f"fold{hold}_arm{arm}.json"
            if fn.exists() and not test:
                continue
            net = train(seed, blocks, hold, arm, test)
            save(net.state_dict(), fn.with_suffix(".pt"))
            rows = score(net, *blocks[hold])
            tmp = fn.with_suffix(".tmp")
            tmp.write_text(json.dumps(rows, allow_nan=False))
            tmp.replace(fn)
            print("complete", seed, hold, arm, flush=True)
    print("DONE", seed, flush=True)


if __name__ == "__main__":
    with threadpool_limits(2):
        main(int(sys.argv[1]), "check" in sys.argv)
