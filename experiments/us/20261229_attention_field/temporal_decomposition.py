"""Post hoc accounting of the 2019 current station-macro RMSE differences.

CPU only. Read archived residuals for the 182-reference layouts. No target
observations, training, fitted correction, new selection or resampling.
"""

import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "real_results"
OUT = HERE / "temporal_results"
ART = HERE.parents[2] / "artifacts/ground_field_v2"
SEEDS = (17, 42)
PAIRS = (
    ("attention_D", "attention_C"),
    ("111_D", "111_C"),
    ("attention_D", "attention"),
    ("111_D", "111"),
    ("attention_D", "111"),
    ("attention", "111"),
    ("attention_C", "attention"),
    ("111_C", "111"),
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def components(errors, month):
    """[seed, layout, issue, code]. Retain the observed time weights per code."""
    e = np.asarray(errors, dtype=float)
    m = np.asarray(month)
    if e.ndim != 4 or m.shape != (e.shape[2],) or np.isinf(e).any():
        raise ValueError("Invalid error panel")
    ok = np.isfinite(e)
    count = ok.sum(2)
    if (count == 0).any() or not (ok == ok[0, 0]).all():
        raise ValueError("Require identical support and eligible codes")
    avg = np.nansum(e, axis=2) / count
    mse = np.nansum(e**2, axis=2) / count
    between = np.zeros_like(avg)
    within = np.zeros_like(avg)
    for key in np.unique(m):
        x = e[:, :, m == key]
        n = np.isfinite(x).sum(2)
        local = np.nansum(x, axis=2) / np.maximum(n, 1)
        between += n * (local - avg) ** 2
        within += np.nansum((x - local[:, :, None]) ** 2, axis=2)
    parts = np.stack((avg**2, between / count, within / count))
    np.testing.assert_allclose(parts.sum(0), mse, rtol=1e-12, atol=1e-12)
    return np.sqrt(mse), parts


def compare(a, b, layouts):
    """An exact change of roots per station before any spatial averaging."""
    ra, pa = a
    rb, pb = b
    delta = ra - rb
    den = ra + rb
    terms = np.divide(pa - pb, den, out=np.zeros_like(pa), where=den > 0)
    np.testing.assert_allclose(terms.sum(0), delta, rtol=1e-11, atol=1e-11)
    bias, between, within = terms.mean((1, 2, 3))
    sites = delta.mean((0, 1))
    result = dict(
        delta_mm=delta.mean(),
        bias_term_mm=bias,
        between_month_mm=between,
        within_month_mm=within,
        demeaned_delta_mm=(np.sqrt(pa[1] + pa[2]) - np.sqrt(pb[1] + pb[2])).mean(),
        month_demeaned_delta_mm=(np.sqrt(pa[2]) - np.sqrt(pb[2])).mean(),
        codes=sites.size,
        improved_codes=int((sites < 0).sum()),
        tied_codes=int((sites == 0).sum()),
        worse_codes=int((sites > 0).sum()),
    )
    rows = []
    by_layout = delta.mean(2)
    for j, name in enumerate(layouts):
        rows.append(
            dict(
                layout=name,
                delta17_mm=by_layout[0, j],
                delta42_mm=by_layout[1, j],
                delta_mm=by_layout[:, j].mean(),
                leave_out_mm=np.delete(by_layout, j, axis=1).mean(),
            )
        )
    return result, rows


def load(model, seed, manifest, layouts):
    key = f"{model}_{seed}"
    root = {"111": "field_learning/fit", "attention": "field_learning/attention"}
    folder = ART / root.get(model, "attention_field/real") / key
    receipt = json.loads((folder / "receipt.json").read_bytes())
    expected = manifest["receipts"][key]
    path = folder / "errors.npz"
    if (receipt["arm"], receipt["seed"], receipt["steps"]) != (model, seed, 26000):
        raise ValueError("Unexpected checkpoint")
    if (
        any(receipt[k] != v for k, v in expected.items())
        or sha(path) != expected["dev"]
    ):
        raise ValueError(f"Changed receipt or errors for {key}")
    if sha(folder.parent / "lock.json") != receipt["lock"]:
        raise ValueError("Changed training lock")
    with np.load(path, allow_pickle=False) as z:
        ts = z["origins"]
        if len(ts) != 180 or ts.min() < 429528 or ts.max() + 6 >= 438288:
            raise ValueError("Expected only the fixed 2019 origins")
        idx = [z["layouts"].tolist().index(name) for name in layouts]
        return ts, z["errors"][idx, :, :, 0]


def immutable(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Changed output {path.name}")
    else:
        with path.open("xb") as stream:
            stream.write(data)


def run():
    manifest = json.loads((SOURCE / "scores.json").read_bytes())
    detail = SOURCE / "detail.csv"
    if sha(detail) != manifest["tables"]["detail"]:
        raise ValueError("Changed score table")
    rows = [
        r
        for r in csv.DictReader(detail.read_text().splitlines())
        if r["density"] == "20"
    ]
    layouts = sorted({r["layout"] for r in rows})
    if (
        len(rows) != 36
        or len(layouts) != 3
        or not all(x.endswith("_0.2") for x in layouts)
    ):
        raise ValueError("Expected three 182-reference layouts")
    published = {
        (r["model"], int(r["seed"]), r["layout"]): float(r["now"]) for r in rows
    }
    values = {}
    support = None
    for model in sorted({m for pair in PAIRS for m in pair}):
        samples = []
        for seed in SEEDS:
            ts, e = load(model, seed, manifest, layouts)
            if support is None:
                support, origins = np.isfinite(e[0]), ts
                if (
                    support.shape != (180, 223)
                    or support.sum() != 33214
                    or support.any(0).sum() != 211
                ):
                    raise ValueError("Changed lead-zero support")
            np.testing.assert_array_equal(ts, origins)
            np.testing.assert_array_equal(
                np.isfinite(e), np.broadcast_to(support, (3, 180, 223))
            )
            samples.append(e[:, :, support.any(0)])
        values[model] = components(
            samples, origins.astype("datetime64[h]").astype("datetime64[M]")
        )
        expected = [
            [published[model, seed, name] for name in layouts] for seed in SEEDS
        ]
        np.testing.assert_allclose(
            values[model][0].mean(2), expected, atol=1e-9, rtol=0
        )

    totals, sensitivity = [], []
    for a, b in PAIRS:
        summary, split = compare(values[a], values[b], layouts)
        contrast = f"{a}-{b}"
        totals.append(dict(contrast=contrast, **summary))
        sensitivity.extend(dict(contrast=contrast, **row) for row in split)
    OUT.mkdir(exist_ok=True)
    files = {}
    for name, table in (("decomposition.csv", totals), ("layouts.csv", sensitivity)):
        buf = io.StringIO(newline="")
        writer = csv.DictWriter(buf, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
        immutable(OUT / name, buf.getvalue().encode())
        files[name] = sha(OUT / name)
    audit = dict(
        scope="Exploratory after inspecting 2019 development. Lead zero, 180 origins, 211 eligible codes, "
        "33214 observations per layout and seed. Three layouts of 182 references, seeds 17 and 42. "
        "No new inference or change to the registered selection.",
        method="Per code, seed and layout, split MSE into squared sample mean error, variance of monthly "
        "means weighted by valid counts, and mean squared deviations within months. Divide each "
        "first-minus-second MSE term by the sum of the two RMSEs, with zero for two perfect fits. "
        "Then average codes, layouts and seeds equally. The three terms add to delta_mm.",
        interpretation="Demeaned columns recompute roots after removing each model's own code or code-month "
        "mean error on the observed sample. These retrospective statistics are not available "
        "forecasts. Count improved codes after averaging six RMSE differences per code. "
        "leave_out_mm averages the two remaining layouts over both seeds.",
        script=sha(Path(__file__)),
        scores=sha(SOURCE / "scores.json"),
        detail=sha(detail),
        verified_archives={k: r["dev"] for k, r in manifest["receipts"].items()},
        files=files,
    )
    immutable(
        OUT / "audit.json",
        (json.dumps(audit, indent=2, sort_keys=True) + "\n").encode(),
    )
    print((OUT / "decomposition.csv").read_text())


if __name__ == "__main__":
    run()
