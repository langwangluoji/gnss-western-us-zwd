"""E1 uses the unchanged v3 optimization, monitoring and evaluation protocol."""

from functools import partial
import sys
import v3_train as train
from gnss_field.ground_field.evolution import EvolutionField

ARMS = ("tcn_fixed", "tcn_memory", "cross_memory")


def configure(phase):
    arm = ARMS[phase]
    train.ARMS[arm] = train.ARMS["space" if phase == 0 else "joint"]
    train.PHASES = tuple((a,) for a in ARMS)
    train.StationGraphField = partial(EvolutionField, cross=phase == 2)
    return arm


if __name__ == "__main__":
    phase = int(sys.argv[1])
    if phase not in range(3):
        raise ValueError("Unknown E1 arm")
    configure(phase)
    train.main()
