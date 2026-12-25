"""Fixed-budget component interventions audited against the two-pass graph."""

import sys
import time
from pathlib import Path

from experiment import OUT, SEEDS, N, j, t, tr, np, sha, write, provenance, Experiment
from domain import HERE, dump, read
from pathway import TAGS, Pathway

DEST = OUT / "pathway"


def check():
    args, y = j.obs.batch(*(a[0] for a in tr.schedule(17, 4)))
    x, g, q, active, h, own = args
    assert not own.isfinite().any()
    t.manual_seed(17)
    net = Experiment("111").cuda()
    with t.no_grad():
        ref = net(*args)[0]
    for tag in TAGS:
        t.manual_seed(17)
        other = Pathway(tag).cuda()
        for k, a in net.state_dict().items():
            t.testing.assert_close(a, other.state_dict()[k], atol=0, rtol=0)
        update = []
        other.update.register_forward_hook(
            lambda module, inputs, out: update.append(
                (inputs[0].detach(), out.detach())
            )
        )
        p, _, par = other(*args)
        assert (p - ref).abs().max() > 1e-6
        loss = (
            (p - y.nan_to_num()).square().mean()
            + 0.035 * tr.composite(p, par, y, q)
            + 0.35 * other.penalty
        )
        loss.backward()
        assert all(
            a.grad is None or t.isfinite(a.grad).all() for a in other.parameters()
        )
        u, v = update[-1]
        if tag == "delta_off":
            assert t.all(u[..., 0] == 0) and t.all(v[..., 0].sigmoid() == 0)
        if tag == "local_off":
            assert t.all(u[..., 2] == 0)
        if tag.startswith("cap"):
            ix = 2 if tag == "cap168" else 3
            gated = other.long.weights
            assert gated[..., ix].sum() > 0
            assert t.all(gated[..., [i for i in range(4) if i != ix]] == 0)
            assert t.all((gated[..., ix] == 0) | (gated[..., ix] == 1))
        if tag == "shared_gate":
            assert t.all(other.long.gating[0].weight.grad == 0)
        with t.no_grad():
            pred = other(
                x.masked_fill(~active[..., None], 812.0),
                g,
                q,
                active,
                h,
                t.randn_like(own),
            )[0]
            t.testing.assert_close(p, pred)
        print(tag, float((p - ref).detach().abs().max() * 45), flush=True)


def train():
    check()
    DEST.mkdir(exist_ok=True)
    files = provenance()
    for s in (
        "pathway.py",
        "pathway_train.py",
        "pathway_plan.json",
        "inductive.py",
        "domain.py",
        "portable.py",
        "attention_model.py",
    ):
        file = HERE / s
        files[file.relative_to(Path.cwd()).as_posix()] = sha(file)
    files["export_sha256"] = sha(OUT / "core/wet_field.py")
    key = DEST / "lock.json"
    dump(
        key,
        dict(inputs=files, seeds=SEEDS, steps=N, tags=TAGS, torch=str(t.__version__)),
    )
    tr.Memory = Pathway
    tr.out = DEST
    plans = {s: tr.schedule(s, N) for s in SEEDS}
    for tag in TAGS:
        for seed in SEEDS:
            folder = DEST / f"{tag}_{seed}"
            if (folder / "receipt.json").exists():
                assert (
                    sha(folder / "final.pt") == read(folder / "receipt.json")["weights"]
                )
                continue
            tic = time.monotonic()
            if not (folder / "done").exists():
                tr.train(seed, tag, plans[seed])
            assert np.isfinite(np.load(folder / "errors.npz")["errors"]).any()
            write(
                folder / "receipt.json",
                dict(
                    arm=tag,
                    seed=seed,
                    steps=N,
                    seconds=time.monotonic() - tic,
                    lock=sha(key),
                    weights=sha(folder / "final.pt"),
                    dev=sha(folder / "errors.npz"),
                    curve=sha(folder / "log.jsonl"),
                ),
            )
            t.cuda.empty_cache()


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        check()
    elif sys.argv[1:] == ["train"]:
        train()
    else:
        raise SystemExit("Choose check or train")
