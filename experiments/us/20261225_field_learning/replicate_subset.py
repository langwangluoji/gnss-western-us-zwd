"""Run one sampling order of the published supplementary subset per process.

Each invocation selects a disjoint subset of the original experiments(slot)
iterator. All model creation, objectives, RNG resets, CUDA kernels, original
locks and training receipts are implemented by replicate_train.train.
"""

import argparse
from domain import HERE, STORE, read, digest
from replicate_capacity import active, FILE, ORDER
import replicate


def selected(worker, slot):
    plan = active()
    n = read(FILE)["allocation"]["assigned"]
    valid = set(plan.assignment(n)[worker])
    return tuple(row for row in replicate.experiments(slot) if row in valid)


def run(worker, slot):
    if (STORE / "verification").exists() or (HERE / "evaluation_seal.json").exists():
        raise RuntimeError("Predictions sealed")
    batch = selected(worker, slot)
    print("replication subset", digest(FILE), worker, slot, batch, flush=True)
    if not batch:
        return
    assert all(k[2] == ORDER[slot] for k in batch)
    assert digest(replicate.LOCK) == read(HERE / "replicate_check.json")["lock"]
    import replicate_train as full
    import experiment as ex
    from attention_model import AttentionField

    assert ex.N == full.STEPS and tuple(ex.SEEDS) == ORDER
    assert full.experiments is replicate.experiments

    def iterator(index):
        assert index == slot
        return iter(batch)

    full.experiments = iterator
    try:
        full.train(slot, ex, AttentionField)
    finally:
        full.experiments = replicate.experiments
    for row in batch:
        folder = replicate.group(*row)
        info = read(folder / "receipt.json")
        assert (
            info["arm"] == row[0]
            and info["init"] == row[1]
            and info["sampler"] == row[2]
        )
        assert info["lock"] == digest(replicate.LOCK) and info["weights"] == digest(
            folder / "final.pt"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--worker", type=int, choices=[0, 1], required=True)
    p.add_argument("--slot", type=int, choices=[0, 1], required=True)
    opt = p.parse_args()
    run(opt.worker, opt.slot)
