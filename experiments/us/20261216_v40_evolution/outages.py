"""Training-only simulated target-site outages; keep the reference network intact."""

import time
import train as original
from train import out, t, np, schedule
from observations import batch
from evolution import Evolution


class Robust(Evolution):
    def __init__(self, arm):
        super().__init__({"robust": "direct", "robustphysics": "physics"}[arm])


def augment(c, m, q, i, gaps):
    args, y = batch(c, m, q, i)
    own = args[-1]
    mask = t.arange(168, device=own.device) >= 168 - gaps[..., None]
    return (*args[:-1], own.masked_fill(mask, float("nan"))), y


def design(seed, n):
    gaps = np.random.default_rng(4000 + seed).choice(
        [0, 2, 5, 11, 23, 71, 168],
        size=(n, 2, 64),
        p=[0.60, 0.06, 0.06, 0.06, 0.06, 0.06, 0.10],
    )
    return [*schedule(seed, n), t.as_tensor(gaps, device="cuda")]


if __name__ == "__main__":
    while not all((out / f"latest_{s}" / "done").exists() for s in [17, 42]):
        if (out / "latest.err").stat().st_size:
            raise RuntimeError("check previous stage")
        time.sleep(15)
    original.Memory = Robust
    original.batch = augment
    for arm in ["robust", "robustphysics"]:
        for seed in [17, 42]:
            if not (out / f"{arm}_{seed}" / "done").exists():
                original.train(seed, arm, design(seed, 26000))
                t.cuda.empty_cache()
