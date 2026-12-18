from pathlib import Path
import sys

here = Path(__file__).resolve().parent
v56 = here.parent / "20261218_v56_transport"
sys.path.insert(0, str(v56))
import eval56 as ev
from flow56 import Model, joint, t, np, pd, root, sp, obs, gpu, hours, sha, json
from evolution import Evolution
from run import geom, site, groups

cache = root / "v57_frozen"
cache.mkdir(exist_ok=True)
source = root / "data_terminal_2020_zeroretrain"
audit = json.loads((source / "ready.json").read_bytes())
day = np.arange(366)
orig = 438288 + day * 24 + day % 24
assert orig[-1] + 6 < 447072
assert not set(groups[sp["fit"]]) & {site[k] for k in geom["test_ids"]}
assert not {site[k] for k in geom["dev_ids"]} & {site[k] for k in geom["test_ids"]}
assert len(geom["test"]) == 222


class Blind(Evolution):
    def forward(self, x, g, q, active, h):
        return super().forward(
            x[..., 1:], g, q, active, h, x.new_full((*q.shape[:2], 168), float("nan"))
        )


def load(arm, seed):
    if arm == "control":
        model = Model(arm, seed)
        path = root / "v56_transport" / f"control_{seed}/final.pt"
        folder = v56
    else:
        model = Blind("blind") if arm == "base" else joint.Model(arm)
        path = (
            root
            / (
                f"v40_evolution/blind_{seed}"
                if arm == "base"
                else f"v48_joint/{arm}_{seed}"
            )
            / "final.pt"
        )
        folder = here.parent / "20261217_v48_joint"
    assert (
        sha(path)
        == pd.read_csv(folder / "manifest.csv")
        .set_index(["arm", "seed"])
        .loc[(arm, seed), "weights"]
    )
    model.load_state_dict(t.load(path, map_location="cpu", weights_only=True))
    return model.cuda().eval()


def main():
    for name in ["train.npy", "hours.npy"]:
        assert sha(source / name) == audit["files"][name]
    ts = np.load(source / "hours.npy")
    np.testing.assert_array_equal(ts, np.arange(hours[0], 447072))
    data = np.load(source / "train.npy", mmap_mode="r")[:, :, 0]
    obs.z = gpu(data.copy()).float()
    obs.d = gpu(geom["test"]).float()
    ev.orig = orig
    for arm in ["base", "temporal", "aux", "graph", "joint", "control"]:
        for seed in [17, 42]:
            net = load(arm, seed)
            for k, ids in sorted(ev.layouts.items()):
                if arm != "control" and not k.endswith(".2"):
                    continue
                assert set(ids) <= set(sp["fit"])
                path = cache / f"{arm}_{seed}_{k}.npz"
                if path.exists():
                    continue
                p, s, _, f, m = ev.infer(net, ids)
                assert (
                    p.shape == (366, 222, 7) and np.isfinite(p).all() and (s > 0).all()
                )
                tmp = path.with_suffix(".tmp.npz")
                np.savez(tmp, p=p, s=s, f=f, memory=m, orig=orig)
                tmp.replace(path)
                print(path.name, flush=True)
            del net
            t.cuda.empty_cache()


if __name__ == "__main__":
    main()
