"""Same network trained against persistence, no v4.8 forecasts at h>0 enter features."""

import model as m
import assess as ev
import torch as t

original = m.load


def current_only(key, seed, fitting):
    grid, base, e = original(key, seed, fitting)
    # Archived errors are forecast minus label; change the baseline to h0.
    p = base[:, 0, :1]
    errors = e + (p - base[:, 0, :7])
    current = t.cat([p.expand(-1, 7), base[:, 0, 7:8].expand(-1, 7)], -1)
    return grid, current[:, None].expand(-1, 2, -1), errors


if __name__ == "__main__":
    # Keep the input grids in make.out and separate all model-specific outputs.
    import sys

    root, home = m.out, m.here
    m.here = ev.here = home / "evolution"
    m.out = ev.out = root / "evolution"
    m.out.mkdir(exist_ok=True)
    m.here.mkdir(exist_ok=True)
    m.load = ev.load = current_only
    if "--eval-only" not in sys.argv:
        m.run()
    ev.assess()
    ev.paired()
