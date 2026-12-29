import json
import numpy as np
import pandas as pd
import torch as t

from world import HERE, layout, draw, sha
from transfer import DESIGN, trigger
from ambiguity import cue_corr, fixed_geometry
from predict_motion import infer
from motion import make
from score_motion import primary, interval_diagnostics, intervened, headings
from score_real import decide


def test_analytic_release():
    trigger()
    for sub in ("mechanism", "ambiguity"):
        root = HERE / sub
        manifest = json.loads((root / "manifest.json").read_bytes())
        for k, h in manifest["sources"].items():
            assert sha(HERE / k) == h
        for name, h in manifest.get("tables", manifest.get("published")).items():
            assert sha(root / (name if name.endswith(".csv") else name + ".csv")) == h
    assert cue_corr(1, 1) == cue_corr(1, -1)
    assert cue_corr(0, 1) > cue_corr(0, -1)
    df = fixed_geometry(1.0).query("axis=='along'")
    np.testing.assert_allclose(df["map"], 4 * (1 - df.accuracy))
    assert (df.posterior <= df["map"] + 1.0e-10).all()
    assert (df.posterior <= df.equal).all()


def test_infer_intervene():
    t.manual_seed(91)
    grid = layout(702, "open", "block")
    sample = draw(grid, [217], 8)
    net = make("111", "signed").eval()
    net.motion.projection.data.fill_(0.31)
    net.motion.capture = True
    inp = [sample.obs, grid.xy, grid.q, sample.issue]
    # The archived graph has a motion() method, not a new decoder module.
    for kind in ("attention", "111"):
        native = make(kind, "native").eval()
        result = infer(native, *inp, "cpu")
        assert set(result) == {"pred"} and result["pred"].shape == (8, 8, 7)
    values = infer(net, *inp, "cpu")
    pred = values["pred"].astype(float)
    r = dict(
        post=sample.target[None],
        truth=sample.target[None],
        sign=sample.sign[None],
        p=np.full((1, 8), 0.5),
        expert_delta=np.ones((1, 8, 8, 7)),
    )
    hdr = headings("main", [("main", 702, "open", "block")], "111", "signed", 17)
    out = interval_diagnostics(hdr, pred[None], r, 0)
    assert out.point.iloc[0] == out.latent.iloc[0]
    d, g = intervened(pred[None], r, {k: v[None] for k, v in values.items()}, hdr, 0)
    assert len(d) == 5 and len(g) == 1
    net.motion.projection.data.zero_()
    removal = infer(net, *inp, "cpu")["pred"]
    np.testing.assert_allclose(
        pred - values["even"] - values["odd"], removal, atol=1e-5, rtol=1e-5
    )
    score = np.mean((removal[..., 0] - sample.target[..., 0]) ** 2)
    np.testing.assert_allclose(
        d.query("change=='remove'").latent.iloc[0], score, rtol=1e-6
    )


def test_uncertainty_and_decision():
    rng = np.random.default_rng(2066)
    rows = []
    for k in range(24):
        for b in ("111", "attention"):
            for seed in (17, 42):
                for arm in ("native", "unsigned", "signed"):
                    loss = rng.normal(10 if arm == "signed" else 11, 0.1)
                    rows.append(
                        dict(
                            backbone=b,
                            arm=arm,
                            seed=seed,
                            template=k,
                            h=0,
                            point=loss,
                            pair=loss,
                        )
                    )
    result = primary(pd.DataFrame(rows))
    assert len(result) == 8 and result.passes.all()
    ci = pd.DataFrame(
        [
            dict(
                endpoint=h,
                sampling="two_way",
                name=name,
                delta17=-0.14,
                delta42=-0.13,
                sim_hi=-0.02,
                estimate=-0.14 if h == "now" else 0.02,
            )
            for name in DESIGN["contrasts"]
            for h in ("now", "future")
        ]
    )
    means = pd.DataFrame(
        {"density": [20, 20], "now": [9.2, 9.1], "model": ["111_S", "attention_S"]}
    )
    assert decide(ci, means)["selected"] == "attention_S"
    ci.loc[ci.name == "attention_S-111", "sim_hi"] = 0.01
    assert decide(ci, means)["selected"] == "111_S"
    ci.loc[ci.endpoint == "future", "estimate"] = 0.051
    assert decide(ci, means)["selected"] == "111"
