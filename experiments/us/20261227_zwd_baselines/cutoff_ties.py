"""Preserve the archived neighbour set across NumPy builds for distance ties.

Only the identity of the lower/higher column at an exact 24/25 tie is stored,
in lexicographic mask order and then query order. No label or score is read.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def choices(dx, masks):
    for i, mask in enumerate(masks):
        if mask.sum() <= 24:
            continue
        selected = dx[:, mask].argsort(axis=1)
        pair = np.flatnonzero(mask)[selected[:, 23:25]]
        values = np.take_along_axis(dx, pair, axis=1)
        for q in np.flatnonzero(values[:, 0] == values[:, 1]):
            a, b = pair[q]
            assert (dx[q, mask] == values[q, 0]).sum() == 2
            yield (i, int(q), int(min(a,b)), int(max(a,b))), int(a>b)


def signature(pairs, masks):
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(masks, dtype=np.uint8).tobytes())
    h.update(np.asarray(pairs, dtype="<i8").tobytes())
    return h.hexdigest()


def record(name, dx, masks):
    """Only for use in the original numerical environment before score checks."""
    pairs, bits = zip(*choices(dx, masks))
    data = dict(mask_index_sha256=signature(pairs, masks), ties=len(pairs),
                packed_big_endian=np.packbits(bits).tobytes().hex())
    with (HERE / f"{name}_ties.json").open("x", encoding="utf8", newline="\n") as f:
        f.write(json.dumps(data, indent=2) + "\n")


def restore(name, dx, masks):
    pairs, _ = zip(*choices(dx, masks))
    data = json.loads((HERE / f"{name}_ties.json").read_bytes())
    if data["ties"] != len(pairs) or signature(pairs, masks) != data["mask_index_sha256"]:
        raise ValueError("Reference masks or tied neighbours changed")
    bits = np.unpackbits(np.frombuffer(bytes.fromhex(data["packed_big_endian"]), np.uint8))
    result = {}
    for (i, q, a, b), back in zip(pairs, bits[:len(pairs)], strict=True):
        result.setdefault(i, []).append((q, a, b, b if back else a))
    return result


def apply_ties(ids, mask_index, ties, covariance):
    # Identical projected coordinates make both RHSs and covariance matrices
    # identical on swapping the two codes. Apply the height lift *after* this.
    for q, a, b, selected in ties.get(mask_index, ()):
        assert ids[q, -1] in (a, b)
        cols = ids[q, :-1]
        np.testing.assert_array_equal(covariance[a, cols], covariance[b, cols])
        assert covariance[a, a] == covariance[b, b]
        ids[q, -1] = selected
