"""Same minibatches and optimization as 111 with crossed routing controls."""

from pathlib import Path
import sys
from time import monotonic

from experiment import OUT, SEEDS, N, j, t, tr, np, sha, write, provenance, Experiment
from domain import HERE, dump, read
from route_model import Route, ROUTES

ROOT = OUT / "route"


def check():
    args, y = j.obs.batch(*(x[0] for x in tr.schedule(17, 4)))
    x, g, q, active, h, own = args
    assert not own.isfinite().any()
    t.manual_seed(17)
    ref = Experiment("111").cuda()
    t.manual_seed(17)
    null = Experiment("101").cuda()
    with t.no_grad():
        full = ref(*args)[0]
        other = null(*args)[0]
    for k in ("route_null", *ROUTES):
        t.manual_seed(17)
        net = Route(k).cuda()
        for key, v in net.state_dict().items():
            t.testing.assert_close(v, ref.state_dict()[key], rtol=0, atol=0)
        seen = []

        def collect(module, inp, out):
            seen.append(out.detach())

        net.route.register_forward_hook(collect)
        p, _, pars = net(*args)
        assert len(seen) == 2
        loss = (
            (p - y.nan_to_num()).square().mean()
            + 0.035 * tr.composite(p, pars, y, q)
            + 0.35 * net.penalty
        )
        loss.backward()
        assert all(a.grad is None or t.isfinite(a.grad).all() for a in net.parameters())
        assert (p - full).abs().max() > 1e-6

        def no_grad(mod):
            return all(
                a.grad is None or not t.count_nonzero(a.grad) for a in mod.parameters()
            )

        assert no_grad(net.node_k) == (
            k in ("route_null", "route_edge", "route_shared_edge")
        )
        assert no_grad(net.edge_k) == (k in ("route_null", "route_node"))
        if k == "route_null":
            t.testing.assert_close(p, other, atol=0, rtol=0)
        if k.startswith("route_shared"):
            assert not no_grad(net.route[0])  # its bias is trainable
            assert t.count_nonzero(net.route[0].weight.grad) == 0
            assert t.count_nonzero(net.route[-1].bias.grad) > 0
            for out in seen:
                t.testing.assert_close(out, out[0, 0, 0].expand_as(out))
        with t.no_grad():
            test = net(
                x.masked_fill(~active[..., None], 179.0),
                g,
                q,
                active,
                h,
                t.randn_like(own),
            )[0]
            t.testing.assert_close(test, p)
        print(k, round(float((p - full).detach().abs().max() * 45), 6), flush=True)


def train():
    check()
    ROOT.mkdir(exist_ok=True)
    files = provenance()
    for filename in (
        "route_model.py",
        "route_train.py",
        "route_plan.json",
        "inductive.py",
        "domain.py",
        "portable.py",
        "attention_model.py",
    ):
        file = HERE / filename
        files[file.relative_to(Path.cwd()).as_posix()] = sha(file)
    files["export_sha256"] = sha(OUT / "core/wet_field.py")
    lock = ROOT / "lock.json"
    dump(
        lock,
        dict(inputs=files, seeds=SEEDS, steps=N, tags=ROUTES, torch=str(t.__version__)),
    )
    tr.Memory = Route
    tr.out = ROOT
    plans = {seed: tr.schedule(seed, N) for seed in SEEDS}
    for tag in ROUTES:
        for seed in SEEDS:
            folder = ROOT / f"{tag}_{seed}"
            receipt = folder / "receipt.json"
            if receipt.exists():
                old = read(receipt)
                assert old["weights"] == sha(folder / "final.pt") and old[
                    "lock"
                ] == sha(lock)
                continue
            tic = monotonic()
            if not (folder / "done").exists():
                tr.train(seed, tag, plans[seed])
            assert np.isfinite(np.load(folder / "errors.npz")["errors"]).any()
            write(
                receipt,
                dict(
                    arm=tag,
                    seed=seed,
                    steps=N,
                    seconds=monotonic() - tic,
                    lock=sha(lock),
                    weights=sha(folder / "final.pt"),
                    dev=sha(folder / "errors.npz"),
                    curve=sha(folder / "log.jsonl"),
                ),
            )
            t.cuda.empty_cache()


if __name__ == "__main__":
    if sys.argv[1:] == ["train"]:
        train()
    elif sys.argv[1:] == ["check"]:
        check()
    else:
        raise SystemExit("Choose check or train")
