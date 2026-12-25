"""Fixed paired training for two grid-anchored vertical response operators."""

from pathlib import Path
import sys
import time

from experiment import OUT, N, SEEDS, tr, j, t, sha, np, write, provenance
from column import Column, TAGS, ground, raise_site
from domain import HERE, dump, read

DEST = OUT / "column"


def check():
    args, y = j.obs.batch(*(a[0] for a in tr.schedule(17, 4)))
    x, g, q, m, h, own = args
    initial = None
    for name in TAGS:
        t.manual_seed(17)
        model = Column(name).cuda()
        p, _, par = model(*args)
        if initial is None:
            initial = p.detach()
        else:
            t.testing.assert_close(initial, p, rtol=1e-5, atol=2e-6)
        train_loss = (
            (p - y.nan_to_num()).square().mean()
            + 0.035 * tr.composite(p, par, y, q)
            + 0.35 * model.penalty
        )
        train_loss.backward()
        assert all(
            a.grad is None or t.isfinite(a.grad).all() for a in model.parameters()
        )
        last = model.scale_model[-1]
        assert (last.weight.grad.abs().max() > 0).item() == model.adaptive
        with t.no_grad():
            # Vary the output so even the adaptive case is checked away from initialization.
            if model.adaptive:
                last.weight.normal_(0, 0.12)
            p, _, (s, r, f) = model(*args)
            reference = p * 45 + 80
            height = model.column_height.clone()
            assert height.min() >= 1.0 and height.max() <= 4.0
            assert reference.min() > 0
            if model.adaptive:
                assert height.std() > 1e-4
            contaminated = model(
                x.masked_fill(~m[..., None], 761.0), g, q, m, h, t.randn_like(own)
            )[0]
            t.testing.assert_close(p, contaminated, rtol=1e-5, atol=1e-5)
            for dz in (100.0, 500.0, 1000.0):
                upper = raise_site(q, dz)
                t.testing.assert_close(ground(q), ground(upper), atol=2e-7, rtol=0)
                pred, _, (st, rt, ft) = model(x, g, upper, m, h)
                diff = (pred * 45 + 80) - reference
                assert (diff < 0).all()
                factor = t.exp(-dz / 1000 / height)
                t.testing.assert_close(
                    pred * 45 + 80, reference * factor, atol=0.002, rtol=1.0e-5
                )
                t.testing.assert_close(st, s * factor, atol=0.002, rtol=1.0e-5)
                t.testing.assert_close(rt, r, atol=0.0001, rtol=1.0e-5)
                t.testing.assert_close(ft, f, atol=0.0001, rtol=1.0e-5)
                print(
                    name,
                    dz,
                    float(diff.max()),
                    float(abs(pred * 45 + 80 - reference * factor).max()),
                    flush=True,
                )


def fit():
    check()
    DEST.mkdir(exist_ok=True)
    files = provenance()
    for s in (
        "column.py",
        "column_train.py",
        "vertical_plan.json",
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
    tr.Memory = Column
    tr.out = DEST
    plans = {seed: tr.schedule(seed, N) for seed in SEEDS}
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
        fit()
    else:
        raise SystemExit("Choose check or train")
