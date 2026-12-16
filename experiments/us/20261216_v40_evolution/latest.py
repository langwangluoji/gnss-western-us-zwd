"""Same direct model and budget; retain only most recent finite local observation."""

import train as original
from train import schedule, t, out
from evolution import Evolution


class Latest(Evolution):
    def __init__(self, arm):
        assert arm == "latest"
        super().__init__("direct")

    def forward(self, x, g, q, active, issue, own, intervention=""):
        keep = (
            own.isfinite().flip(-1).long().cumsum(-1).flip(-1) == 1
        ) & own.isfinite()
        return super().forward(
            x, g, q, active, issue, own.masked_fill(~keep, float("nan")), intervention
        )


if __name__ == "__main__":
    import time

    while not all(
        (out / f"{arm}_{seed}" / "done").exists()
        for arm in original.arms
        for seed in (17, 42)
    ):
        if (out / "train.err").stat().st_size:
            raise RuntimeError("review queue")
        time.sleep(20)
    original.Memory = Latest
    for seed in (17, 42):
        if not (out / f"latest_{seed}" / "done").exists():
            original.train(seed, "latest", schedule(seed, 26000))
