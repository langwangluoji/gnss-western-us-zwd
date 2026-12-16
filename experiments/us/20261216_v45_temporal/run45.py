import sys, time, json, hashlib
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "20261216_v44_density"))
import density as d
from density import tr, t, np, ev, root, extra, sp
import observations as obs
from outages import design
from encoders import Candidate, arms, limits
import pandas as pd

out = root / "v45_temporal"
out.mkdir(exist_ok=True)
obs.strict_past = d.gpu(np.arange(-336, 0))


def batch(c, m, q, i, gaps):
    args, y = obs.batch(c, m, q, i)
    own = args[-1]
    gap = t.where(gaps == 168, 336, gaps)
    mask = t.arange(336, device=own.device) >= 336 - gap[..., None]
    return (*args[:-1], own.masked_fill(mask, float("nan"))), y


tr.batch = batch
tr.Memory = Candidate
tr.out = out


def check():
    args, y = batch(*(x[0] for x in design(17, 8)))
    assert args[-1].size(-1) == 336
    for a in arms + ["lagadaptive"]:
        t.manual_seed(17)
        net = Candidate(a).cuda()
        p, _, par = net(*args)
        loss = p.square().mean() + net.penalty + tr.composite(p, par, y, args[2])
        loss.backward()
        assert all(
            t.isfinite(v.grad).all() for v in net.parameters() if v.grad is not None
        )
        assert net.local_projection.weight.grad.abs().max() > 0
        with t.no_grad():
            missing = t.full_like(args[-1], float("nan"))
            masked = net(*args[:-1], missing)[0]
            assert masked.isfinite().all() and (p - masked).abs().max() > 0.001
            n = net.long.n
            x = args[0].clone()
            own = args[-1].clone()
            x[..., : 336 - n] = 900
            own[..., : 336 - n] = 900
            t.testing.assert_close(p, net(x, *args[1:-1], own)[0])
        print(
            "check",
            a,
            sum(x.numel() for x in net.parameters()),
            float(loss.detach()),
            flush=True,
        )


def run(a, s, plan):
    folder = out / f"{a}_{s}"
    if not (folder / "done").exists():
        start = time.monotonic()
        tr.train(s, a, plan)
        (folder / "elapsed").write_text(str(time.monotonic() - start))
    dest = folder / "dense"
    dest.mkdir(exist_ok=True)
    net = Candidate(a).cuda().eval()
    net.load_state_dict(
        t.load(folder / "final.pt", map_location="cpu", weights_only=True)
    )
    if not (dest / "errors.npz").exists():
        sp["layouts"].update(extra)
        ev.layouts = list(extra)
        try:
            e = ev.assess(net, dest)
        finally:
            ev.layouts = tr.layouts
        assert np.all(
            np.isfinite(e) == np.isfinite(np.load(folder / "errors.npz")["errors"][0])
        )
        np.savez(dest / "tmp.npz", errors=e, origins=tr.orig, layouts=list(extra))
        (dest / "tmp.npz").replace(dest / "errors.npz")
    result = []
    for sub, n in [(folder, 3), (dest, 2)]:
        e = np.load(sub / "errors.npz")["errors"]
        result.extend([float(tr.macro(e[j::n])[1:].mean()) for j in range(n)])
    print("finished", a, s, result, flush=True)
    return np.mean(result)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    else:
        sig = hashlib.sha256(
            b"".join(
                f.read_bytes()
                for f in [
                    Path(__file__),
                    here / "encoders.py",
                    Path(d.__file__),
                    Path(tr.__file__),
                    Path(obs.__file__),
                ]
            )
        ).hexdigest()
        tag = out / "wrapper"
        if tag.exists():
            assert tag.read_text() == sig
        tag.write_text(sig)
        plans = {s: design(s, 26000) for s in (17, 42)}

        def fit(a):
            scores = []
            for s, plan in plans.items():
                scores.append(run(a, s, plan))
                t.cuda.empty_cache()
            return float(np.mean(scores))

        scores = {a: fit(a) for a in arms}
        best = min(scores, key=scores.get)
        print("lag selection", best, scores, flush=True)
        scores["lag" + best] = fit("lag" + best)
        (out / "selection.json").write_text(json.dumps(scores, indent=2))
