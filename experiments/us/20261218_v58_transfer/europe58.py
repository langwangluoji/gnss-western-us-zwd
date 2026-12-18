from pathlib import Path
import sys, math, time

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "20261218_v57_frozen"))
from predict57 import Blind, t, np, pd, root, gpu, sha, json, joint
from cnn57 import inputs
import model, dual
from train import objective, composite

# All local steps are native six-hour records. Convert only clock features to UTC.
clock = model.clocks
dual.clocks = model.clocks = lambda step: clock(step * 6)
cache = root / "v58_transfer"
source = Path("artifacts/campaigns/europe_transfer_20261126/cache/data.npz")
assert (
    sha(source)
    == json.loads(
        Path("research/europe_transfer_20261126/data_audit.json").read_text(
            encoding="utf-8-sig"
        )
    )["pack_sha256"]
)
data = np.load(source)
times = data["hours"]
assert (np.diff(times) == 6).all() and (times % 6 == 0).all()
train, dev, test = [np.where(data["role"] == r)[0] for r in ("train", "dev", "confirm")]
groups = data["groups"]
assert not set(groups[train]) & set(groups[np.r_[dev, test]])
assert not set(groups[dev]) & set(groups[test])
# Only training sites are copied to the device.
z = gpu(data["values"][:, train, 0].copy())
g = gpu(data["static"][:, :8])
assert t.isfinite(g).all()
cut = int(np.searchsorted(times, np.datetime64("2024-01-01", "h").astype(int)))
assert len(times) - cut == 1464
N = 12000
past = gpu(np.arange(-336, 1))
lead = gpu(np.arange(7))


def plan(seed):
    rng = np.random.default_rng(seed + 58)
    idx = np.unique(groups[train], return_index=True)[1]
    candidates = np.argsort(rng.random((2 * N, len(idx)), dtype="f"), 1)
    split = idx[candidates[:, :176]]
    c, q = split[:, :128], split[:, 128:]
    assert not (groups[train[c]][:, :, None] == groups[train[q]][:, None]).any()
    return [gpu(a.reshape(N, 2, -1)) for a in (c, q, rng.integers(336, cut - 6, 2 * N))]


def fit(seed, arm, seq, n=N):
    dest = cache / f"eu_{arm}_{seed}.pt"
    t.manual_seed(seed)
    net = (Blind("blind") if arm == "blind" else joint.Model("joint")).cuda()
    if dest.exists() and n == N:
        net.load_state_dict(t.load(dest, weights_only=True))
        return net.eval()
    opt = t.optim.AdamW(net.parameters(), fused=True)
    c, q, h = cur = [a[0].clone() for a in seq]
    coords = g[gpu(train)]
    mask = t.ones_like(c, dtype=t.bool)

    def step():
        opt.zero_grad(set_to_none=True)
        x = z[h[:, :, None] + past, c[:, :, None]]
        y = (z[h[:, :, None] + lead, q[:, :, None]] - 80) / 45
        query = coords[q]
        p, r, par = net(x, coords[c], query, mask, h[:, 0] + int(times[0] // 6))
        loss = (
            objective(p, r, y, query, arm)
            + 0.035 * composite(p, par, y, query)
            + 0.35 * net.penalty
        )
        loss.backward()
        return loss.detach(), t.nn.utils.clip_grad_norm_(net.parameters(), 3)

    stream = t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        for _ in range(4):
            step()
    t.cuda.current_stream().wait_stream(stream)
    graph = t.cuda.CUDAGraph()
    with t.cuda.graph(graph):
        loss, norm = step()
    for i in range(n):
        for dst, a in zip(cur, seq):
            dst.copy_(a[i])
        opt.param_groups[0]["lr"] = (
            0.0004 * min((i + 1) / 400, 1) * (0.55 + 0.45 * math.cos(math.pi * i / n))
        )
        graph.replay()
        opt.step()
        if (i + 1) % 1000 == 0 or i + 1 == n:
            print(seed, arm, i + 1, float(loss), float(norm), flush=True)
            assert t.isfinite(loss + norm)
    if n == N:
        t.save(net.state_dict(), dest)
    return net.eval()


@t.inference_mode()
def predict(net):
    rows = []
    idw = []
    for i in gpu(np.arange(cut, len(times))).split(8):
        X = z[i[:, None, None] + past, gpu(np.arange(len(train)))[:, None]]
        args = (
            X,
            g[gpu(train)].expand(len(i), -1, -1),
            g[gpu(test)].expand(len(i), -1, -1),
            t.ones_like(X[..., 0], dtype=t.bool),
        )
        y = net(*args, i + int(times[0] // 6))[0] * 45 + 80
        rows.append(y.cpu().numpy())
        v, m, _ = inputs(*args)
        assert (m[..., -1] > 0).all()
        idw.append(v[..., -1:].expand_as(y).cpu().numpy())
    return np.concatenate(rows), np.concatenate(idw)


if __name__ == "__main__":
    if "--check" in sys.argv:
        for arm in ["blind", "joint"]:
            fit(17, arm, plan(17), 2)
    else:
        for seed in [17, 42]:
            seq = plan(seed)
            for arm in ["blind", "joint"]:
                net = fit(seed, arm, seq)
                p, ref = predict(net)
                assert np.isfinite(p).all()
                np.save(cache / f"eu_{arm}_{seed}.npy", p)
                np.save(cache / "eu_idw.npy", ref)
                del net
                t.cuda.empty_cache()
