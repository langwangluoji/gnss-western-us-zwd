"""Cross-score two fields with identical covariances and different conditional means."""

import argparse
import json
from collections import defaultdict

import numpy as np
import pandas as pd
import torch as t

from matched_field import BASE, matched_cases, record
from motion import make
from fit_motion import guard, verify, folder
from world import HERE, MEAN, VELOCITY, blocks, reports, sha, write_json, lock
from predict_motion import members, infer
from matched_score import summarize

DEST = HERE / "matched"
LAWS = ("M", "G")


def fourth(g, batch):
    cp, cm = [blocks(g, v)[0] for v in (VELOCITY, -VELOCITY)]
    y = reports(g, batch.obs)
    # Fixed rule independent of realized values: use the report pair with
    # largest absolute theoretical covariance difference. Break ties by index.
    i, j = np.unravel_index(np.triu(abs(cp - cm), k=1).argmax(), cp.shape)
    if i == j:
        i, j = 0, 1
    scale = cp[i, i] * cp[j, j]
    z = (y[:, i] ** 2 - cp[i, i]) * (y[:, j] ** 2 - cp[j, j]) / scale
    obs = z.mean() - 0.5 * (cp[i, j] + cm[i, j]) ** 2 / scale
    theory = 0.5 * (cp[i, j] - cm[i, j]) ** 2 / scale
    return obs, theory


def panels():
    data = defaultdict(list)
    tags = []
    rows = []
    for (template, geo, gap), g, cases in matched_cases():
        tags.append(dict(template=template, layout=geo, mask=gap))
        for law, (batch, post, linear) in zip(LAWS, cases):
            obs, theory = fourth(g, batch)
            rows.append(
                dict(
                    **tags[-1],
                    law=law,
                    statistic=obs,
                    expected=theory if law == "M" else 0.0,
                )
            )
            for key, value in dict(
                obs=batch.obs,
                xy=g.xy,
                q=g.q,
                issue=batch.issue,
                truth=batch.target - MEAN,
                post=post,
                linear=linear,
            ).items():
                data[law + key].append(value)
    r = {k: np.stack(x) for k, x in data.items()}
    assert len(tags) == 192 and (r["Glinear"] == r["Gpost"]).all()
    np.testing.assert_array_equal(np.isfinite(r["Mobs"]), np.isfinite(r["Gobs"]))
    np.testing.assert_array_equal(r["Missue"], r["Gissue"])
    return pd.DataFrame(tags), r, pd.DataFrame(rows)


def model_info(law, b, arm, seed):
    parent = folder(b, arm, seed)
    orig = verify(parent)
    if law == "M":
        return parent, orig
    path, rec = record(b, arm, seed)
    for k in ("seed", "initial", "initial_native", "steps", "batch", "parameters"):
        assert orig[k] == rec[k]
    assert orig["train"] != rec["train"]
    return path, rec


def frozen(path, arm, b, rec):
    state = t.load(path / "last.pt", weights_only=True, map_location="cpu")
    assert state["lock"] == rec["lock"] and state["step"] == rec["updates"]
    model = make(b, arm)
    model.load_state_dict(state["net"])
    if arm != "native":
        model.motion.capture = True
    return model.cuda().eval()


def evaluate(x, model, arm):
    rows = []
    odd = []
    for j in range(len(x[0])):
        if j % 96 == 0:
            guard()
        parts = infer(model, *(a[j] for a in x))
        rows.append(parts["pred"])
        if arm == "signed":
            odd.append(parts["odd"])
    out = dict(pred=np.stack(rows))
    if odd:
        out["odd"] = np.stack(odd)
    return out


def performance(y, r, eval_law, select, slice0):
    # These operations commute with the posterior expectation.
    target = select(r[eval_law + "truth"])[..., slice0]
    post = select(r[eval_law + "post"])[..., slice0]
    linear = select(r[eval_law + "linear"])[..., slice0]
    f = select(y)[..., slice0]

    def mean(v):
        return v.mean((1, 2))

    err = mean((f - post) ** 2)
    departure = mean((f - linear) ** 2)
    align = 2 * mean((f - linear) * (post - linear))
    gap = mean((post - linear) ** 2)
    np.testing.assert_allclose(err, departure - align + gap, atol=1.0e-9)
    return dict(
        excess=err,
        departure=departure,
        twice_alignment=align,
        available=gap,
        actual=mean((f - target) ** 2),
        oracle=mean((post - target) ** 2),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    t.set_num_threads(1)
    tags, r, kurt = panels()
    if args.check:
        print("All 192 masks, clocks and linear predictors match")
        print(kurt.groupby(["law", "layout"])[["statistic", "expected"]].mean())
        return
    DEST.mkdir(exist_ok=True)
    sources = {
        p: sha(HERE / p)
        for p in (
            "matched_design.json",
            "matched_field.py",
            "matched_train.py",
            "world.py",
            "predict_motion.py",
            "matched_evaluate.py",
            "matched_score.py",
        )
    }
    lock(BASE / "score.json", sources)
    kurt.groupby(["law", "layout"])[["statistic", "expected"]].mean().to_csv(
        DEST / "moments.csv", float_format="%.12g"
    )
    kurt.to_csv(BASE / "moment_samples.csv", index=False)
    runs, rows, files = [], [], {}
    for fit in LAWS:
        for b, arm, seed in members():
            path, rec = model_info(fit, b, arm, seed)
            runs.append(dict(law=fit, **rec))
            model = None
            for test in LAWS:
                key = f"{fit}_{test}_{b}_{arm}_{seed}"
                p = BASE / f"{key}.npz"
                if p.with_suffix(".json").exists():
                    info = json.loads(p.with_suffix(".json").read_bytes())
                    assert info == dict(checkpoint=rec["checkpoint"], sha=sha(p))
                    with np.load(p) as archive:
                        values = dict(archive)
                else:
                    if model is None:
                        model = frozen(path, arm, b, rec)
                    values = evaluate(
                        [r[test + c] for c in ("obs", "xy", "q", "issue")], model, arm
                    )
                    if not all(np.isfinite(v).all() for v in values.values()):
                        raise FloatingPointError(key)
                    with p.open("wb") as file:
                        np.savez(file, **values)
                    write_json(
                        p.with_suffix(".json"),
                        dict(checkpoint=rec["checkpoint"], sha=sha(p)),
                    )
                files[key] = sha(p)
                print(key, flush=True)
                pred = values["pred"].astype(float)
                outs = {arm: pred}
                if "odd" in values:
                    outs["zero"] = pred - values["odd"]
                for name, f in outs.items():
                    for operator, select in (
                        ("point", lambda x: x),
                        ("pair", lambda x: x[:, :, ::2] - x[:, :, 1::2]),
                    ):
                        for h in (0, 6):
                            panel = performance(f, r, test, select, h)
                            rows.append(
                                tags.assign(
                                    fit=fit,
                                    test=test,
                                    backbone=b,
                                    arm=name,
                                    seed=seed,
                                    output=operator,
                                    h=h,
                                    **panel,
                                )
                            )
            del model
            t.cuda.empty_cache()
    write_json(DEST / "runs.json", runs)
    summarize(pd.concat(rows), DEST, BASE)
    write_json(
        DEST / "manifest.json",
        dict(
            sources=sources,
            files=files,
            tables={p.name: sha(p) for p in sorted(DEST.glob("*.csv"))},
            runs=sha(DEST / "runs.json"),
        ),
    )


if __name__ == "__main__":
    main()
