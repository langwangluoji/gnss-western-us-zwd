"""Frozen 2019 forward passes on exactly the geometry of the sounding sites."""

import json
import sys
import time
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "20261218_v56_transport"))
import eval56 as ev
from evolution import Evolution
from flow56 import Model, gpu, hours, joint, np, obs, pd, root, sha, sp, t

out = root / "sonde19"
cfg = json.loads((here / "protocol.json").read_bytes())


class Blind(Evolution):
    def forward(self, x, g, q, active, h):
        return super().forward(
            x[..., 1:], g, q, active, h, x.new_full((*q.shape[:2], 168), float("nan"))
        )


def load(arm, seed):
    folder = here.parent / "20261217_v48_joint"
    if arm == "control":
        net = Model(arm, seed)
        path = root / f"v56_transport/control_{seed}/final.pt"
        folder = here.parent / "20261218_v56_transport"
    elif arm == "base":
        net = Blind("blind")
        path = root / f"v40_evolution/blind_{seed}/final.pt"
    else:
        net = joint.Model(arm)
        path = root / f"v48_joint/{arm}_{seed}/final.pt"
    digest = sha(path)
    assert (
        digest
        == pd.read_csv(folder / "manifest.csv")
        .set_index(["arm", "seed"])
        .loc[(arm, seed), "weights"]
    )
    net.load_state_dict(t.load(path, map_location="cpu", weights_only=True))
    return net.cuda().eval(), digest


def main():
    query = np.load(out / "query.npz")
    q, times = query["q"], query["times"]
    assert times.min() - 336 >= hours[0] and times.max() <= hours[-1] < 438288
    ts = np.pad(times, (0, (-len(times)) % 6), mode="edge")
    g = obs.g.cpu().numpy()
    for arm in ["control", "cut", "joint", "graph", "base"]:
        for seed in cfg["seeds"]:
            model, digest = load("control" if arm == "cut" else arm, seed)
            if arm == "control" and seed == 17:
                old = ev.orig.copy()
                ev.orig = old[:6]
                key = cfg["layouts"][0]
                p = ev.infer(model, sp["layouts"][key])[0]
                stored = np.load(root / f"v56_transport/control_17_{key}.npz")["p"][:6]
                print("2019 replay max mm", np.max(np.abs(p - stored)), flush=True)
                np.testing.assert_allclose(p, stored, atol=0.003, rtol=1e-5)
            ev.orig = ts
            obs.d = gpu(q).float()
            for key in cfg["layouts"]:
                ids = np.asarray(sp["layouts"][key])
                assert set(ids) <= set(sp["fit"])
                if arm == "cut":
                    d = (
                        np.linalg.norm(g[ids, None, :2] - q[None, :, :2], axis=-1)
                        * 1000
                    )
                    ids = ids[d.min(1) >= 25]
                path = out / f"{arm}_{seed}_{key}.npz"
                if path.exists():
                    with np.load(path) as z:
                        assert (
                            z["digest"] == digest
                            and np.array_equal(z["ids"], ids)
                            and np.array_equal(z["times"], times)
                            and np.array_equal(z["q"], q)
                        )
                    continue
                start = time.monotonic()
                p = ev.infer(model, ids)[0][: len(times)]
                assert np.isfinite(p).all() and p.shape == (len(times), len(q), 7)
                tmp = path.with_suffix(".tmp.npz")
                np.savez(tmp, p=p, digest=digest, ids=ids, q=q, times=times)
                tmp.replace(path)
                print(
                    path.name, len(ids), round(time.monotonic() - start, 1), flush=True
                )
            del model
            t.cuda.empty_cache()


if __name__ == "__main__":
    main()
