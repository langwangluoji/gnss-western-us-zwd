"""Hold 336-hour input and attention backbone fixed, force the widest pool."""

import run45 as base
from run45 import t, tr, Path, out, json, hashlib, np, sys
from encoders import Candidate


def widest(module, args, y):
    return t.cat([y[..., :3] * 0 - 1e3, y[..., 3:] * 0], -1)


class Wide(Candidate):
    def __init__(self, name):
        assert name == "wide"
        super().__init__("adaptive")
        self.long.gating.register_forward_hook(widest)


if __name__ == "__main__":
    base.Candidate = tr.Memory = Wide
    marker = out / "control"
    sig = hashlib.sha256(
        Path(__file__).read_bytes() + (out / "wrapper").read_bytes()
    ).hexdigest()
    if marker.exists():
        assert sig == marker.read_text()
    marker.write_text(sig)
    scores = json.loads((out / "expanded.json").read_text())
    scores["wide"] = float(
        np.mean([base.run("wide", s, base.design(s, 26000)) for s in (17, 42)])
    )
    (out / "complete.json").write_text(json.dumps(scores, indent=2))
