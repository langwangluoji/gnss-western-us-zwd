"""Bind the one asynchronous experiment to the original paired CUDA trainer."""

from unittest.mock import patch
import fit_motion as fit
from pair_gate import check_gate
from pair_read import ARMS, WORK, make, sources, training


def source():
    return {
        **fit.source(),
        **sources("pair_gate.py", "pair_train.py"),
        "pair_read_results/gate/manifest.json": check_gate(),
    }


def compare():
    signature = source()
    with patch.multiple(
        fit,
        OUT=WORK,
        ARMS=ARMS,
        make=make,
        training_cases=training,
        source=lambda: signature,
    ):
        fit.main()


if __name__ == "__main__":
    compare()
