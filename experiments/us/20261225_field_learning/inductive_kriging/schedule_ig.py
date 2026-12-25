"""Use the archived paired training draws without allocating a GPU."""

from pathlib import Path
import ast
import sys
import numpy as np

DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR.parent))
from domain import GF, WORK, US, ROOT, digest, read

N = 26000
BANDWIDTHS = (50, 100, 200)
METHODS = ("raw", "lift")
SEEDS = (17, 42)
ARCH = GF / "data_v1"
RUN = US / "20261215_v37_dynamics" / "run.py"
CONFIG = GF / "tongji_v3/formal_01" / "contract.json"
PRIVATE = WORK / "kriging_ig"


def files():
    return (
        [
            ARCH / k
            for k in ("geometry.npz", "hours.npy", "train.npy", "dev.npy", "split.csv")
        ]
        + [GF / f"refinement_v4_backbone/samples_{s}.npz" for s in SEEDS]
        + [CONFIG, RUN]
    )


def verify():
    expected = read(WORK / "fit/lock.json")["inputs"]
    records = {}
    for f in files():
        k = f.relative_to(ROOT).as_posix()
        records[k] = digest(f)
        assert records[k] == expected[k]
    return records


def plan(seed, n=N):
    """Execute just the original schedule function, with NumPy as its output device."""
    assert seed in SEEDS and 1 <= n <= N
    code = RUN.read_text(encoding="utf-8-sig")
    node = next(
        c
        for c in ast.parse(code).body
        if isinstance(c, ast.FunctionDef) and c.name == "schedule"
    )
    geom = np.load(ARCH / "geometry.npz")
    cfg = read(CONFIG)
    hours = np.load(ARCH / "hours.npy")
    assert hours[-1] < 438288
    env = dict(
        np=np,
        root=GF,
        geom=geom,
        sp=cfg["split"],
        hours=hours,
        groups=geom["train_groups"],
        gpu=np.asarray,
    )
    exec(compile(ast.Module(body=[node], type_ignores=[]), RUN.name, "exec"), env)
    c, mask, q, issue = env["schedule"](seed, n)
    assert c.shape == mask.shape == (n, 2, 365) and q.shape == (n, 2, 64)
    sizes = mask.sum(-1)
    assert sizes.min() > 0 and np.all(
        mask == (np.arange(c.shape[-1]) < sizes[..., None])
    )
    # Every pseudo-query is excluded across the full graph, by physical group.
    details = dict(
        seed=seed,
        steps=n,
        draws=2 * n,
        query_nodes=q.size,
        reference_nodes=int(sizes.sum()),
        low=int(sizes.min()),
        high=int(sizes.max()),
        earliest=int(issue.min()) - 23,
        latest=int(issue.max()),
    )
    return c, mask, q, (issue - hours[0]).astype("i8"), details
