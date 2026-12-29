"""Audit all seven lead-specific macro changes without fitting a calibration."""

import importlib.util
import numpy as np
import pandas as pd

from verify_real import inputs, MODELS, SEEDS, close
from world import HERE, PRIOR, OUT, sha, write_json

spec = importlib.util.spec_from_file_location(
    "archived_temporal", PRIOR / "temporal_decomposition.py"
)
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
DEST = HERE / "temporal_results"
PAIRS = (
    [(f"{b}_S", f"{b}_U") for b in MODELS[:2]]
    + [(f"{b}_{arm}", b) for b in MODELS[:2] for arm in ("S", "U")]
    + [("attention_S", "111"), ("attention", "111")]
)


def read(info, model, seed, layouts):
    parent = {
        "111": OUT.parent / "field_learning/fit",
        "attention": OUT.parent / "field_learning/attention",
    }
    name = f"{model}_{seed}"
    path = parent.get(model, OUT / "real") / name / "errors.npz"
    assert sha(path) == info["receipts"][name]["dev"]
    with np.load(path, allow_pickle=False) as a:
        ix = [list(a["layouts"]).index(k) for k in layouts]
        return a["origins"], a["errors"][ix].astype(float)


def main():
    info, data = inputs()
    detail = data["detail"].query("density==20").set_index(["model", "seed", "layout"])
    layouts = sorted(detail.index.unique("layout"))
    assert len(layouts) == 3
    prior_table = pd.read_csv(PRIOR / "temporal_results/decomposition.csv").set_index(
        "contrast"
    )
    cache = {}
    support = None
    for name in MODELS:
        members = []
        for s in SEEDS:
            dates, e = read(info, name, s, layouts)
            if support is None:
                support = np.isfinite(e[0])
                origins = dates
                assert e.shape == (3, 180, 223, 7) and support[..., 0].sum() == 33214
                assert origins.min() >= 429528 and origins.max() + 6 < 438288
            np.testing.assert_array_equal(dates, origins)
            np.testing.assert_array_equal(
                np.isfinite(e), np.broadcast_to(support, e.shape)
            )
            members.append(e)
        v = np.stack(members)
        month = dates.astype("datetime64[h]").astype("datetime64[M]")
        for h in range(7):
            field = "now" if h == 0 else f"h{h}"
            mask = support[..., h].any(0)
            assert mask.sum() == 211
            values = prior.components(v[..., h][..., mask], month)
            score = [[detail.loc[(name, s, k), field] for k in layouts] for s in SEEDS]
            close(values[0].mean(2), score)
            cache[name, h] = values
    records = []
    sensitivity = []
    for h in range(7):
        for a, b in PAIRS:
            terms, ls = prior.compare(cache[a, h], cache[b, h], layouts)
            key = dict(h=h, contrast=f"{a}-{b}")
            records.append(key | terms)
            sensitivity.extend(key | row for row in ls)
            if h == 0 and a == "attention":
                for k, v in terms.items():
                    close(prior_table.loc["attention-111", k], v)
    DEST.mkdir(exist_ok=True)
    files = {}
    for name, table in [("decomposition", records), ("layouts", sensitivity)]:
        filename = DEST / f"{name}.csv"
        payload = pd.DataFrame(table).to_csv(
            index=False, float_format="%.15g", lineterminator="\n"
        )
        prior.immutable(filename, payload.encode())
        files[filename.name] = sha(filename)
    write_json(
        DEST / "manifest.json",
        dict(
            sources={
                p: sha(HERE / p)
                for p in (
                    "real_results/scores.json",
                    "verify_real.py",
                    "temporal_audit.py",
                    "../20261229_attention_field/temporal_decomposition.py",
                    "../20261229_attention_field/temporal_results/decomposition.csv",
                )
            },
            tables=files,
            scope="2019 development only, error = prediction - observation. Station-mean squared bias, between-month and within-month error variance differences divided by the sum of RMSEs per member, layout and station, then averaged. Demeaning uses observed errors retrospectively. No recalibration.",
        ),
    )
    print(
        pd.DataFrame(records).query("h==0").iloc[:, :6].round(5).to_string(index=False)
    )


if __name__ == "__main__":
    main()
