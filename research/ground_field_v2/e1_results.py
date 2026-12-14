"""Collect E1 only after all six Slurm jobs finish, or audit historical baselines offline."""

import sys
import json
import numpy as np
from e1_submit import v3
import v3_collect

old = v3.LOCAL / "formal_01"
new = v3.LOCAL / "e1_results"


def collect(client, run, note):
    jobs = run(v3.HERE + "cat jobs.txt").splitlines()
    assert len(jobs) == 6 and all(j.split()[-1].isdigit() for j in jobs)
    assert run(v3.HERE + "find checkpoints -name done.json | wc -l") == "6"
    v3_collect.DEST = new
    v3_collect.HERE = v3.HERE
    v3_collect.collect(client, run, note)


def audit(baseline):
    arms = ["space", "joint"]
    if not baseline:
        arms += ["tcn_fixed", "tcn_memory", "cross_memory"]
        a, b = [json.loads((p / "contract.json").read_bytes()) for p in (old, new)]
        assert all(
            a[k] == b[k]
            for k in (
                "origins",
                "split",
                "data_sha256",
                "normalization",
                "monitor_indices",
            )
        )
        assert (
            b["contract"]
            == "19ee3278ce12f76ed1ada1c9fef358b0a778aed3e3d64ca07dbcc0a69dae0382"
        )
    for arm in arms:
        root = old if arm in ("space", "joint") else new
        curves = []
        for seed in (17, 42):
            name = f"{arm}_off_mean_{seed}"
            d = root / "checkpoints" / name
            with (
                np.load(d / "errors.npz") as f,
                np.load(
                    old / "checkpoints" / f"space_off_mean_{seed}" / "errors.npz"
                ) as ref,
            ):
                for k in ("layouts", "origins"):
                    np.testing.assert_array_equal(f[k], ref[k])
                e = f["errors"].astype(float)
                np.testing.assert_array_equal(
                    np.isfinite(e), np.isfinite(ref["errors"])
                )
                count = np.isfinite(e).sum(1)
                rmse = np.sqrt(np.nansum(e**2, axis=1) / count.clip(1))
                macro = np.nanmean(np.where(count > 0, rmse, np.nan), axis=1)
                reported = json.loads((d / "done.json").read_bytes())["by_layout"]
                np.testing.assert_allclose(
                    macro, [reported[k]["rmse"] for k in f["layouts"]], atol=1e-5
                )
                curves.append(
                    np.stack(
                        [
                            macro[np.char.endswith(f["layouts"], "_" + p)].mean(0)
                            for p in ("0.1", "0.2", "0.4")
                        ]
                    )
                )
        print(arm, np.mean(curves, axis=0).round(4))


if __name__ == "__main__":
    if sys.argv[1:] == ["collect"]:
        v3.deploy(action=collect)
    audit(sys.argv[1:] == ["baseline"])
