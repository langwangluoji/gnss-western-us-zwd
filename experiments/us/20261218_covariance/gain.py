"""Fit convex gains on internal calibration errors, then score frozen rules."""

from paired import summarise
from factors import *


def load_batch(paths):
    arrays = []
    for path in paths:
        with np.load(path) as z:
            a, b, c = [z[k].astype(float) for k in ("old", "direct", "localized")]
            assert np.array_equal(np.isfinite(a[..., 0]), np.isfinite(b[..., 0]))
            assert np.array_equal(np.isfinite(a[..., 0]), np.isfinite(c[..., 0]))
            arrays.append(
                np.stack(
                    [
                        a[..., 0],
                        b[..., 0] - a[..., 0],
                        c[..., 0] - a[..., 0],
                        1 - (c[..., 1] / a[..., 1]) ** 2,
                    ],
                    -1,
                )
            )
    return np.stack(arrays)


def solve(x, method):
    e, d, l = x[:, :3].T
    X = x[:, 1:3]

    def slope(e, d):
        return np.clip(-(e * d).sum() / max((d * d).sum(), 1e-10), 0, 1)

    a = (slope(e, d), 0)
    b = (0, slope(e, l))
    c = slope(e + l, d - l)
    if method == "shrink_direct":
        return a
    if method == "shrink_local":
        return b
    if method == "blend":
        return c, 1 - c
    w = np.linalg.lstsq(X, -e, rcond=None)[0]
    if min(w) >= 0 and sum(w) <= 1:
        return w
    return min([a, b, (c, 1 - c)], key=lambda u: np.mean((e + X @ u) ** 2))


def fit(z, label):
    rules = {}
    for method in [
        "fixed",
        "shrink_direct",
        "shrink_local",
        "blend",
        "joint",
        "adaptive",
    ]:
        W = np.zeros((7, 3, 2))
        for h in range(1 if method == "fixed" else 7):
            x = (z if method == "fixed" else z[..., h, :]).reshape(-1, 4)
            x = x[np.isfinite(x).all(1)]
            w = solve(x, method)
            W[h] = w
            if method == "fixed":
                W[:] = w
            if method == "adaptive":
                for k in range(3):
                    sub = x[np.digitize(x[:, 3], [0.1, 0.3]) == k]
                    if len(sub) >= 1000:
                        W[h, k] = solve(sub, method)
            for k in range(3 if method == "adaptive" else 1):
                weights.append(
                    [
                        label,
                        method,
                        h,
                        k,
                        *W[h, k],
                        1 - W[h, k].sum(),
                        (
                            len(x)
                            if method != "adaptive"
                            else (np.digitize(x[:, 3], [0.1, 0.3]) == k).sum()
                        ),
                    ]
                )
        rules[method] = W
    return rules


if __name__ == "__main__":
    weights = []
    scores = []
    pairs = []
    sources = []
    hashes = pd.read_csv(here / "manifest.csv").set_index("file").sha
    for a, b in [(4, 8), (2, 4), (1, 2), (6, 8)]:
        for state in ["cold", "warm"]:
            label = f"{a}_{b}_{state}"
            paths = sorted(out.glob("gain_" + label + "_*.npz"))
            assert len(paths) == 6
            sources.extend([[p.name, sha(p)] for p in paths])
            rules = fit(load_batch(paths), label)
            other = sorted(
                p
                for p in out.glob(f"gain_*_{state}_*.npz")
                if not p.name.startswith("gain_" + label + "_")
            )
            assert len(other) == 18
            x = load_batch(other).reshape(-1, 4)
            x = x[np.isfinite(x).all(1)]
            w = solve(x, "blend")
            rules["transfer"] = np.broadcast_to(w, (7, 3, 2))
            weights.append([label, "transfer", -1, 0, *w, 0, len(x)])
            rules["equal"] = np.full((7, 3, 2), 0.5)
            dev = [
                out
                / p.name.replace(
                    "gain_" + label + "_",
                    "arrive_" if label == "4_8_cold" else "arrive_" + label + "_",
                )
                for p in paths
            ]
            assert all(sha(p) == hashes[p.name] for p in dev)
            z = load_batch(dev)
            e, d, l, v = np.moveaxis(z, -1, 0)
            k = np.digitize(v, [0.1, 0.3])
            methods = {"old": e, "direct": e + d, "localized": e + l}
            for m, W in rules.items():
                assert W.min() >= 0 and W.sum(-1).max() <= 1.000001
                u, w = np.moveaxis(W[np.arange(7), k], -1, 0)
                methods[m] = e + u * d + w * l
            summary = {}
            for m, y in methods.items():
                summary[m] = summarise(y.reshape(2, 3, 180, 223, 7))
                scores.append([label, m, *summary[m][0].mean(0)])
            for m in (
                "joint",
                "adaptive",
                "shrink_direct",
                "shrink_local",
                "blend",
                "transfer",
                "equal",
            ):
                for ref in methods:
                    if m == ref:
                        continue
                    val, tm, sp = [r - s for r, s in zip(summary[m], summary[ref])]
                    for j, lead in enumerate(["now", "future", "h6"]):
                        pairs.append(
                            [
                                label,
                                m,
                                ref,
                                lead,
                                *val[:, j],
                                val[:, j].mean(),
                                *np.quantile(tm[:, j], [0.025, 0.975]),
                                *np.quantile(sp[:, j], [0.025, 0.975]),
                            ]
                        )
            print(label, scores[-2:], flush=True)
    for name, rows, cols in [
        ("weights", weights, "case method lead bin direct local old count"),
        ("scores", scores, "case method now future h6"),
        ("pairs", pairs, "case method ref lead seed17 seed42 delta tlo thi slo shi"),
        ("sources", sources, "file sha"),
    ]:
        pd.DataFrame(rows, columns=cols.split()).to_csv(
            here / f"gain_{name}.csv", index=False, float_format="%.8f"
        )
