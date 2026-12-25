"""Conditional-moment identities for the three nested reference networks.

Before the release, prepare() only needs the reference-only forecasts.
After the release, run() scores the prescribed population of observations.
"""

import numpy as np
import pandas as pd

from domain import HERE, inputs, table, digest, dump, read
from information_issue import VAR, nested, pairs, evidence as archive
from resampling import Blocks, DRAWS, ratio, stats
from thin_scores import METHODS, packets, plan

PRE = HERE / "information_design.csv"
CHECK = HERE / "information_checks.json"
KINDS = ("level0", "level6", "increment0")
ZERO = ("df", "de", "fe", "residual01", "residual12")
UPDATES = ((0, 1), (1, 2), (0, 2))


def vector(a, kind, left, right):
    if kind == "level0":
        return a[..., 0]
    if kind == "level6":
        return a[..., 6]
    if kind == "increment0":
        return a[:, left, 0] - a[:, right, 0]
    raise ValueError(kind)


def snapshot(layout, ix, left, right):
    """All entries at a given layout are evaluated on the same measured history."""
    bank = {}
    with np.load(VAR / (layout + ".npz")) as v:
        for tag, seed, p, sd in packets(layout, ix):
            assert (tag, seed) not in bank
            entry = {}
            for kind in KINDS:
                mean = vector(p, kind, left, right)
                var = {}
                if sd is not None:
                    if kind == "increment0":
                        var[""] = v[f"v{seed}"]
                        var["diagonal_"] = sd[:, left, 0] ** 2 + sd[:, right, 0] ** 2
                    else:
                        var[""] = vector(sd, kind, left, right) ** 2
                entry[kind] = (mean, var)
            bank[tag, seed] = entry
    return bank


def terms(chain, y=None):
    """Record-level raw products, in mm or mm^2. No centering or clipping."""
    m = [x[0] for x in chain]
    d = m[1] - m[0]
    f = m[2] - m[1]
    ans = dict(d=d, f=f, df=d * f)
    for i, j in UPDATES:
        ans[f"movement{i}{j}"] = (m[j] - m[i]) ** 2
    for prefix in chain[0][1]:
        for i in range(3):
            ans[f"{prefix}v{i}"] = chain[i][1][prefix]
    if y is not None:
        e = y - m[2]
        ans.update(de=d * e, fe=f * e)
        for i in range(3):
            ans[f"mse{i}"] = (y - m[i]) ** 2
    return ans


def complete(averages):
    """Derive differences only after paired aggregation."""
    a = averages.copy()

    def check(x, y):
        return np.testing.assert_allclose(x, y, rtol=2e-9, atol=5e-9, equal_nan=True)

    check(a["movement02"], a["movement01"] + a["movement12"] + 2 * a["df"])
    if "de" in a:
        a.update(cross01=a["df"] + a["de"], cross12=a["fe"], cross02=a["de"] + a["fe"])
    for i, j in UPDATES:
        name = f"{i}{j}"
        move = a["movement" + name]
        if "de" in a:
            a["gain" + name] = a[f"mse{i}"] - a[f"mse{j}"]
            check(a["gain" + name], move + 2 * a["cross" + name])
        for prefix in ("", "diagonal_"):
            if prefix + "v0" in a:
                delta = a[prefix + f"v{i}"] - a[prefix + f"v{j}"]
                a[prefix + "variance" + name] = delta
                a[prefix + "residual" + name] = delta - move
    return a


class Pool:
    """Space-time multiplicities are shared by the whole chain and all methods."""

    def __init__(self, block, kind, q, left, right, y):
        if kind == "increment0":
            a, s = block.pair_weights(q, left, right, "midpoint")
        else:
            a, s = block.A, block.s
        shape = (len(block.time), a.shape[1])
        self.size = int(np.prod(shape))
        self.ok = np.isfinite(y)
        self.index = (block.t[:, None] * shape[1] + s[None])[self.ok]
        self.n = np.bincount(self.index, minlength=self.size)
        assert self.ok.sum() > 0 and self.n.sum() == self.ok.sum()
        self.weights = (block.B[:, :, None] * a[:, None, :]).reshape(len(block.B), -1)
        self.total = self.weights @ self.n

    def add(self, v):
        if not np.isfinite(v[self.ok]).all():
            raise ValueError("Missing prediction in matched analysis")
        return np.bincount(self.index, weights=v[self.ok], minlength=self.size)

    def avg(self, cell):
        x = np.column_stack(list(cell.values()))
        result = ratio(self.weights @ x, self.total[:, None])
        return dict(zip(cell, result.T))


def panel(data, y=None, draws=DRAWS):
    ix, _ = nested(data)
    left, right, _ = pairs(data["q"])
    if y is None:
        obs = dict.fromkeys(KINDS)
    else:
        use = y[ix].astype(float)
        allow = (np.isfinite(y).sum(0) >= 120) & (np.isfinite(use).sum(0) >= 30)
        use = np.where(allow[None], use, np.nan)
        obs = {k: vector(use, k, left, right) for k in KINDS}
        blocks = Blocks(data["ts"][ix], data["q"], draws=draws, anchor=data["ts"][0])
        resources = {k: Pool(blocks, k, data["q"], left, right, obs[k]) for k in KINDS}
    full = snapshot("full", ix, left, right)
    for policy in plan.TYPES:
        sums = {}
        for j in range(plan.N):
            low, mid = [
                snapshot(f"{policy}_{n}_{j}", ix, left, right) for n in plan.SIZES
            ]
            assert set(full) == set(low) == set(mid)
            for key in full:
                tag, seed = key
                for kind in KINDS:
                    chain = [v[key][kind] for v in (low, mid, full)]
                    target = obs[kind]
                    pop = (
                        chain[0][0].size if target is None else resources[kind].ok.sum()
                    )
                    fn = np.mean if target is None else resources[kind].add
                    raw = terms(chain, target)
                    dst = sums.setdefault((tag, kind, int(pop)), {})
                    for name, value in raw.items():
                        dst[name] = dst.get(name, 0.0) + fn(value)
            del low, mid
        for (tag, kind, n), cell in sums.items():
            times = plan.N * sum(m == tag for m, s in full)
            assert times in (plan.N, 2 * plan.N)
            avg = {k: v / times for k, v in cell.items()}
            if y is not None:
                avg = resources[kind].avg(avg)
            yield kind, tag, policy, n, complete(avg)


def evidence(inventory=False):
    if inventory and not CHECK.is_file():
        return {"pending": CHECK.name}
    rec = read(CHECK)
    assert rec["variances"] == archive()
    assert rec["code"] == digest(HERE / "information.py") and rec["design"] == digest(
        PRE
    )
    return dict(archive=rec["variances"], check=digest(CHECK))


def prepare():
    plan.open_plan()
    rec = archive()
    rows = []
    for kind, tag, policy, n, info in panel(inputs()):
        rows.extend(
            dict(panel=kind, model=tag, policy=policy, n=n, metric=k, estimate=v)
            for k, v in info.items()
        )
    df = pd.DataFrame(rows)
    assert df.estimate.notna().all() and df.model.nunique() == len(METHODS)
    table(PRE, df)
    dump(
        CHECK,
        dict(
            variances=rec,
            code=digest(HERE / "information.py"),
            design=digest(PRE),
            rows=len(df),
        ),
    )
    print(evidence())


def compare(series):
    rows = []
    for kind in KINDS:
        for tag in METHODS:
            contrasts = {}
            family = []
            for policy in plan.TYPES:
                n, metrics = series[kind, tag, policy]
                contrasts.update({f"{policy}:{k}": v for k, v in metrics.items()})
                if tag == "continued" and kind != "level6":
                    family.extend(f"{policy}:{k}" for k in ZERO)
            if family:
                assert len(family) == 10
            assert len({series[kind, tag, p][0] for p in plan.TYPES}) == 1
            results = stats(contrasts, family)
            results[["policy", "metric"]] = results.name.str.split(":", expand=True)
            rows.append(results.drop(columns="name").assign(panel=kind, model=tag, n=n))
    return pd.concat(rows, ignore_index=True)


def run(data, y, folder, manifest, draws=DRAWS):
    if manifest is not None:
        assert evidence() == manifest["fixed"]["information"]
    series = {(k, m, p): (n, c) for k, m, p, n, c in panel(data, y, draws)}
    df = compare(series)
    table(folder / "information.csv", df)
    print("Nested networks", len(df), "scores and contrasts", flush=True)


if __name__ == "__main__":
    prepare()
