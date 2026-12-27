"""Paired ordinary kriging at 2019 development issues. See supplement.json."""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for key in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "BLIS"):
    os.environ[key + "_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd

from climate import ARCH, DATA, HERE, ROOT, START, US, digest, read, table
from cutoff_ties import choices, signature, apply_ties
from evaluate import calendar_data
from dev_statistics import dev_data
from geostatistics import kriging, spatial_inputs


def restore(dx, patterns, record):
    """Restore only the original cutoff choices, without reading any scores."""
    pairs = [pair for pair, _ in choices(dx, patterns)]
    if len(pairs) != record["ties"] or signature(pairs, patterns) != record["mask_index_sha256"]:
        raise ValueError("Reference masks or tied neighbours changed")
    packed = np.frombuffer(bytes.fromhex(record["packed_big_endian"]), np.uint8)
    bits = np.unpackbits(packed)[:len(pairs)]
    np.testing.assert_array_equal(np.packbits(bits), packed)
    lookup = {}
    for (i, j, a, b), bit in zip(pairs, bits, strict=True):
        lookup.setdefault(i, []).append((j, a, b, b if bit else a))
    return lookup


def estimates(g, q, z, br, bq, record):
    cov, dx, _, lift = spatial_inputs(g, q)
    patterns, inverse = np.unique(np.isfinite(z), axis=0, return_inverse=True)
    ties = restore(dx, patterns, record)
    pred = np.empty((2, len(z), len(q)))
    for k, mask in enumerate(patterns):
        ii = np.flatnonzero(inverse.ravel() == k)
        ids, w = kriging(cov, dx, mask)
        # The two columns have identical covariance and distance, but their
        # heights and reports differ. Restore the column before both lifts.
        apply_ties(ids, k, ties, cov)
        wh = w * np.take_along_axis(lift, ids, axis=1)
        obs, bg = z[ii][:, ids], br[ii][:, ids]
        pred[0, ii] = (wh * obs).sum(-1)
        pred[1, ii] = bq[ii] + (wh * (obs - bg)).sum(-1)
        np.testing.assert_allclose(
            pred[1, ii] - pred[0, ii], bq[ii] - (wh * bg).sum(-1),
            rtol=0, atol=2e-9,
        )
    assert np.isfinite(pred).all()

    # Independently solve for the weights and the Lagrange multiplier.
    worst = 0.0
    for i in np.linspace(0, len(z) - 1, 12, dtype=int):
        active = np.flatnonzero(np.isfinite(z[i]))
        nearest = active[dx[:, active].argsort(axis=1)[:, :24]]
        apply_ties(nearest, inverse.ravel()[i], ties, cov)
        for j in np.linspace(0, len(q) - 1, 18, dtype=int):
            r = nearest[j]
            system = np.ones((25, 25))
            system[:-1, :-1] = cov[np.ix_(r, r)]
            system[-1, -1] = 0
            rhs = np.r_[np.exp(-dx[j, r] / 250), 1]
            w = np.linalg.solve(system, rhs)[:-1]
            y0 = w @ (lift[j, r] * z[i, r])
            y1 = bq[i, j] + w @ (lift[j, r] * (z[i, r] - br[i, r]))
            worst = max(worst, np.abs(pred[:, i, j] - [y0, y1]).max())
    assert worst < 2e-9
    return pred, worst


def main():
    tie_file = HERE / "kriging_ties.json"
    assert digest(tie_file) == "712235b9d396940502b081ba056f3771f76047f2e85bcc717cd25f7beca8c9bf"
    frozen = read(tie_file)
    expected = frozen["sha256"].pop("20261227_gpt3_field/kriging.csv")
    for source in (read(HERE / "supplement.json"), frozen):
        for name, sha in source["sha256"].items():
            assert digest(US / name) == sha, name
    # calendar_data calls climate.prepare and verifies the training lock.
    pos, field, day = calendar_data()
    contract = DATA.parent / "tongji_v3/formal_01/contract.json"
    inputs = read(ARCH / "replay.json")["inputs"]
    assert digest(contract) == inputs[contract.relative_to(ROOT).as_posix()]
    split = read(contract)["split"]
    ts, q, y, labels = dev_data()
    np.testing.assert_array_equal(pos[-len(q):], q)
    assert set(labels) == set(frozen["layouts"])
    assert len(labels) == 9 and len(np.unique(ts)) == 180
    truth = y[:, :, 0].astype(float)
    ok = np.isfinite(truth)
    sites = np.flatnonzero(ok.any(0))
    assert len(sites) == 211 and ok.sum() == 33214
    times = ts - START
    background = field[day[times]].astype(float)
    bq = background[:, -len(q):]
    train = np.load(DATA / "train.npy", mmap_mode="r")
    assert train.shape == (len(day), len(pos) - len(q), 3)
    rows = []
    for name in labels:
        ids = np.asarray(split["layouts"][name])
        density = round(100 * float(name.split("_")[-1]))
        assert len(ids) == {10: 91, 20: 182, 40: 363}[density]
        assert np.isin(ids, split["fit"]).all()
        obs = train[times[:, None], ids, 0].astype(float)
        pred, worst = estimates(pos[ids].astype(float), q.astype(float), obs,
                                background[:, ids], bq, frozen["layouts"][name])
        err = pred - truth
        np.testing.assert_array_equal(np.isfinite(err), np.broadcast_to(ok, err.shape))
        rmse = np.sqrt(np.nanmean(err[:, :, sites] ** 2, axis=1)).mean(1)
        check = [np.mean([np.linalg.norm(e[ok[:, j], j]) / np.sqrt(ok[:, j].sum())
                          for j in sites]) for e in err]
        np.testing.assert_allclose(rmse, check, rtol=0, atol=1e-11)
        rows.append(dict(layout=name, density=density, references=len(ids), issues=len(ts),
                         sites=len(sites), n=ok.sum(), kriging_mm=rmse[0],
                         gpt3_kriging_mm=rmse[1], delta_mm=rmse[1] - rmse[0]))
        print(name, "max augmented solve difference (mm)", worst, flush=True)
    scores = pd.DataFrame(rows)
    table(HERE / "kriging.csv", scores)
    assert digest(HERE / "kriging.csv") == expected
    print(scores.groupby("references")[["kriging_mm", "gpt3_kriging_mm", "delta_mm"]].mean())


if __name__ == "__main__":
    main()
