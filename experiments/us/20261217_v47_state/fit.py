from state import Update, arms, t
import numpy as np, time, hashlib, json
from pathlib import Path
from torch.nn import functional as F

out = Path("artifacts/ground_field_v2/v47_state_final")
t.set_num_threads(2)


def dataset(seed):
    paths = sorted(out.glob(f"fit_{seed}_*.npz"))
    assert len(paths) == 15
    chunks = []
    for p in paths:
        a = np.load(p)
        assert a["ends"].max() + 6 < 429528 and a["x"].shape == (10, 72, 120, 29)
        chunks.append(np.concatenate([a["x"], a["y"]], -1).transpose(0, 2, 1, 3))
    z = np.concatenate(chunks).reshape(-1, 72, 36)
    return t.tensor(z[np.isfinite(z[..., 29:]).any((1, 2))], device="cuda")


def fit(seed, arm, data):
    folder = out / f"{arm}_{seed}"
    folder.mkdir(exist_ok=True)
    if (folder / "final.pt").exists():
        return
    t.manual_seed(seed)
    model = Update(arm).cuda()
    opt = t.optim.AdamW(model.parameters(), lr=0.0015, fused=True)
    history = []
    start = time.monotonic()
    for length, steps, batch in [(6, 500, 384), (24, 700, 256), (72, 400, 128)]:
        idx = t.randint(len(data), (steps, batch, 1), device="cuda")
        hour = t.randint(73 - length, (steps, batch, 1), device="cuda") + t.arange(
            length, device="cuda"
        )
        sample = data[idx[0], hour[0]].clone()

        def fb():
            opt.zero_grad(set_to_none=True)
            y = sample[..., 29:]
            mu, sd = model(sample[..., :29])
            err = mu - y.nan_to_num()
            score = (err / 15).square() + 0.35 * (sd.log() + 0.5 * (err / sd).square())
            loss = score.masked_fill(
                ~y.isfinite(), 0
            ).sum() / y.isfinite().sum().clamp_min(1)
            loss.backward()
            return loss.detach(), t.nn.utils.clip_grad_norm_(model.parameters(), 2.0)

        stream = t.cuda.Stream()
        stream.wait_stream(t.cuda.current_stream())
        with t.cuda.stream(stream):
            for _ in range(3):
                fb()
        t.cuda.current_stream().wait_stream(stream)
        graph = t.cuda.CUDAGraph()
        with t.cuda.graph(graph):
            loss, norm = fb()
        for j in range(steps):
            sample.copy_(data[idx[j], hour[j]])
            graph.replay()
            opt.step()
            if j % 100 == 99:
                assert np.isfinite(float(loss) + float(norm))
                history.append([length, j + 1, float(loss), float(norm)])
        print(seed, arm, length, round(time.monotonic() - start, 1), flush=True)
    with t.no_grad():
        x = sample[..., :29].clone()
        p, s = model(x)
        x[:, 36:] = 0
        q, u = model(x)
        t.testing.assert_close(p[:, :36], q[:, :36])
        t.testing.assert_close(s[:, :36], u[:, :36])
        assert p.isfinite().all() and (s > 0).all()
    (folder / "log.json").write_text(json.dumps(history))
    t.save(model.state_dict(), folder / "tmp.pt")
    (folder / "tmp.pt").replace(folder / "final.pt")


if __name__ == "__main__":
    tag = out / "fit.sha"
    sig = hashlib.sha256(
        Path(__file__).read_bytes()
        + Path(__file__).with_name("state.py").read_bytes()
        + (out / "build.sha").read_bytes()
    ).hexdigest()
    if tag.exists():
        assert tag.read_text() == sig
    tag.write_text(sig)
    for seed in (17, 42):
        while len(list(out.glob(f"fit_{seed}_*.npz"))) < 15:
            time.sleep(5)
        data = dataset(seed)
        for arm in arms:
            fit(seed, arm, data)
        del data
