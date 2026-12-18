"""Matched history, delayed innovation and mixed-window diagnostics."""

from window import *
from paired import summarise
import sys

grid = [0, *windows, 336]
files = []
scores = []
pairs = []
terrain = []
prior = pd.read_csv(here / "manifest.csv").set_index("file").sha
old = pd.read_csv(here / "gain_scores.csv").set_index(["case", "method"])
elevation = geom["dev"][:, 2] * 3000


def read(a, b, w, off=False):
    ps = names(a, b, w)
    if w in (0, 336):
        label = f"{a}_{b}_" + ("cold" if not w else "warm")
        prefix = "" if label == "4_8_cold" else label + "_"
        ps = [out / ("arrive_" + prefix + p.name.split("_", 3)[-1]) for p in ps]
    if off:
        ps = [p.with_name("gate_" + p.name) for p in ps]
    rows = []
    v = n = 0
    for p in ps:
        digest = sha(p)
        files.append([p.name, digest])
        with np.load(p) as z:
            if off:
                rows.append(z["e"])
                v += int(z["valid"])
                n += int(z["total"])
            elif w in (0, 336):
                assert digest == prior[p.name]
                rows.append(
                    np.stack([z[k][..., 0] for k in ("direct", "localized", "old")], -1)
                )
            else:
                rows.append(z["e"])
    return np.stack(rows).reshape(2, 3, 180, 223, 7, -1).astype(float), v / max(n, 1)


def compare(label, w, method, ref, x, y):
    val, tm, sp = [r - s for r, s in zip(x, y)]
    for j, lead in enumerate(("now", "future", "h6")):
        pairs.append(
            [
                label,
                w,
                method,
                ref,
                lead,
                *val[:, j],
                val[:, j].mean(),
                *np.quantile(tm[:, j], [0.025, 0.975]),
                *np.quantile(sp[:, j], [0.025, 0.975]),
            ]
        )


def evaluate(a, b, gate):
    label = f"{a}_{b}"
    stats = {}
    for w in grid:
        data, _ = read(a, b, w)
        d, l, p = np.moveaxis(data, -1, 0)
        if not w:
            cold = l
            cold_d = d
            mask = np.isfinite(d)
        methods = {
            "direct": d,
            "localized": l,
            "prior": p,
            "equal": (d + l) / 2,
            "split": (d + cold) / 2,
            "double": (d + cold_d) / 2,
        }
        rate = np.nan
        if gate and w in (1, 6):
            z, rate = read(a, b, w, True)
            methods["off"] = z[..., 0]
        for m, e in methods.items():
            assert np.array_equal(np.isfinite(e), mask)
            per = np.sqrt(np.nanmean(e**2, axis=2))
            h = np.nanmean(per, axis=(0, 1, 2))
            if m not in ("prior", "localized"):
                stats[w, m] = summarise(e)
                np.testing.assert_allclose(
                    stats[w, m][0].mean(0), [h[0], h[1:].mean(), h[-1]], atol=1e-7
                )
            if w in (0, 336) and m in ("direct", "equal", "localized"):
                x = old.loc[(label + ("_warm" if w else "_cold"), m)]
                np.testing.assert_allclose(
                    [h[0], h[1:].mean(), h[-1]], x[["now", "future", "h6"]], atol=1e-6
                )
            scores.append(
                [label, w, m, *h, h[1:].mean(), rate if m == "off" else np.nan]
            )
            for group, idx in [
                ("low", elevation < 500),
                ("mid", (elevation >= 500) & (elevation < 1500)),
                ("high", elevation >= 1500),
            ]:
                terrain.append(
                    [
                        label,
                        w,
                        m,
                        group,
                        np.nanmean(per[:, :, idx, 0]),
                        np.nanmean(per[:, :, idx, 1:]),
                    ]
                )
        for m in ("equal", "split", "off"):
            if (w, m) in stats:
                compare(label, w, m, "direct", stats[w, m], stats[w, "direct"])
        for ref in ("double", "equal"):
            compare(label, w, "split", ref, stats[w, "split"], stats[w, ref])
        if w:
            compare(
                label, w, "direct", "cold_equal", stats[w, "direct"], stats[0, "equal"]
            )
            compare(
                label,
                w,
                "direct",
                "previous",
                stats[w, "direct"],
                stats[grid[grid.index(w) - 1], "direct"],
            )
        print(label, w, flush=True)
    for w in grid[:-1]:
        compare(label, w, "direct", "full", stats[w, "direct"], stats[336, "direct"])


if __name__ == "__main__":
    gate = "--gate" in sys.argv
    for a, b in cases:
        evaluate(a, b, gate)
    assert len(files) == len(set(x[0] for x in files)) == (288 if gate else 240)
    for name, rows, cols in [
        ("scores", scores, "case hours method h0 h1 h2 h3 h4 h5 h6 future eligible"),
        (
            "pairs",
            pairs,
            "case hours method ref lead seed17 seed42 delta tlo thi slo shi",
        ),
        ("terrain", terrain, "case hours method group now future"),
        ("sources", files, "file sha"),
    ]:
        pd.DataFrame(rows, columns=cols.split()).to_csv(
            here / f"window_{name}.csv", index=False, float_format="%.8f"
        )
