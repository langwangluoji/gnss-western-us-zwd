"""Deploy a signed-by-digest code overlay. The verified data archive is reused read-only."""

import io
import json
from pathlib import Path
import re
import sys
import tarfile
import time

from tongji_v3 import LOCAL, REPO, RUN as SMOKE, ROOT, JOB, digest, deploy

NEW = ROOT + "/runs/20261212_ground_field_v3_formal_01"
BUNDLE = LOCAL / "formal.tar.gz"
PLAN = [(p, s) for p in range(6) for s in (17, 42)]
HERE = f'cd {NEW}; test "$(pwd -P)" = {NEW}; test -O .; '
SCRIPT = (
    JOB.split('"$py" -c')[0]
    .replace(SMOKE, NEW)
    .replace("00:15:00", "24:00:00")
    .replace("ZSY_GF3_check", "ZSY_GF3")
    .replace("set -euo", "#SBATCH --signal=B:USR1@240\nset -euo")
    + """
test -f manifest.sha256
sha256sum -c manifest.sha256
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec "$py" -u research/ground_field_v2/v3_train.py "$1" "$2"
"""
)


def pack(extra_paths=()):
    import hashlib
    import numpy as np

    p = REPO / "artifacts/ground_field_v2/refinement_v4_backbone"
    cfg = json.loads((p / "protocol.json").read_bytes())
    cfg = {k: cfg[k] for k in ("origins", "monitor_indices", "split")}
    cfg["split"] = {k: cfg["split"][k] for k in ("fit", "calibration", "layouts")}
    cfg["normalization"] = json.loads((LOCAL / "remote_smoke.json").read_bytes())["normalization"]
    assert len(cfg["origins"]) == 180 and len(cfg["split"]["layouts"]) == 9
    assert len(cfg["split"]["fit"]) == 908 and len(cfg["split"]["calibration"]) == 120
    cfg["data_sha256"] = (LOCAL / "sha256.txt").read_text().strip()
    files = {"train.sh": SCRIPT.encode()}
    for path in ("research/ground_field_v2/v3_train.py", "src/gnss_field/ground_field/v3.py", *extra_paths):
        files[path] = (REPO / path).read_bytes()
    groups = np.load(p.parent / "data_v1/geometry.npz")["train_groups"]
    fit = np.isin(np.arange(len(groups)), cfg["split"]["fit"])
    for seed in (17, 42):
        name = f"samples_{seed}.npz"
        with np.load(p / name) as a:
            c, q = a["context"], a["query"]
            assert c.shape == (80000, 1028) and q.shape == (80000, 64)
            assert not c[:, ~fit].any() and fit[q].all()
            assert not c[np.arange(len(c))[:, None], q].any()
            for i, j in zip(*np.where((groups[:, None] == groups) & ~np.eye(len(groups), dtype=bool))):
                assert not (c[:, i] & (q == j).any(1)).any()
        files[name] = (p / name).read_bytes()

    def manifest():
        return "".join(f"{hashlib.sha256(v).hexdigest()}  {k}\n" for k, v in files.items())

    cfg["contract"] = hashlib.sha256((manifest() + json.dumps(cfg, sort_keys=True)).encode()).hexdigest()
    files["contract.json"] = json.dumps(cfg).encode()
    files["manifest.sha256"] = manifest().encode()
    with tarfile.open(BUNDLE, "w:gz", compresslevel=1) as tar:
        for name, content in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            info.mode = 0o600
            tar.addfile(info, io.BytesIO(content))
    (BUNDLE.with_suffix("").with_suffix(".sha256")).write_text(digest(BUNDLE))
    (BUNDLE.parent / "train.sh").write_bytes(files["train.sh"])
    print(cfg["contract"], BUNDLE.stat().st_size)


def submit(client, run, note):
    sha = (BUNDLE.with_suffix("").with_suffix(".sha256")).read_text()
    if digest(BUNDLE) != sha:
        raise ValueError("Changed bundle")
    src = (LOCAL / "sha256.txt").read_text().strip()
    if not re.fullmatch("[0-9a-f]{64}", src):
        raise ValueError("Invalid checksum")
    note(
        run(
            f'cd {SMOKE}; test "$(pwd -P)" = {SMOKE}; test -O .; test ! -L dev.tar.gz; '
            f'echo "{src}  dev.tar.gz" | sha256sum -c -; test -x "$HOME/.conda/envs/ZhouSiyu/bin/python"; '
            'df -Pk .; sinfo -h -p A800 -o "%P %a %l %G"'
        )
    )
    run(f'cd {ROOT}/runs; test "$(pwd -P)" = {ROOT}/runs; test -O .; mkdir -m 700 {NEW}')
    note("New formal run " + NEW)
    run(HERE + "mkdir cache logs tmp results checkpoints")
    with client.open_sftp() as ftp:
        ftp.put(str(BUNDLE), NEW + "/formal.tar.gz", confirm=True)
    note(
        run(
            HERE + f'echo "{sha}  formal.tar.gz" | sha256sum -c -; '
            f"tar --no-same-owner -xzf {SMOKE}/dev.tar.gz; tar --no-same-owner -xzf formal.tar.gz; "
            "sha256sum -c manifest.sha256; bash -n train.sh; "
            'sbatch --test-only --chdir="$PWD" train.sh 0 17'
        )
    )
    ids = []
    for phase, seed in PLAN:
        dependency = f"--dependency=afterok:{ids[-1]} --kill-on-invalid-dep=yes" if ids else ""
        receipt = run(
            HERE + f"sbatch --parsable {dependency} --chdir={NEW} -J G3p{phase}s{seed} "
            f"-o {NEW}/logs/%j.out -e {NEW}/logs/%j.err train.sh {phase} {seed}"
        )
        job = receipt.split(";")[0]
        if not job.isdigit():
            raise RuntimeError("Check Slurm receipt " + receipt)
        ids.append(job)
        note(f"Formal phase={phase} seed={seed} job={job}")
        run(HERE + f'echo "{phase} {seed} {job}" >> jobs.txt')
    note("Formal queue submitted. Slurm owns execution; closing this window stops only reporting.")
    monitor(client, run, note)


def monitor(client, run, note):
    jobs = run(HERE + "cat jobs.txt")
    ids = [line.split()[2] for line in jobs.splitlines()]
    if not ids or not all(x.isdigit() for x in ids):
        raise ValueError("Missing receipts")
    arg = ",".join(ids)
    previous = None
    while True:
        state = run(f"squeue -h -j {arg} -o '%i %T %M %R' || true")
        if state != previous:
            note(state or "Querying completed jobs")
            previous = state
        active = [row.split()[0] for row in state.splitlines() if " RUNNING " in row]
        for job in active:
            if job in ids:
                note(run(HERE + f"tail -n 2 logs/{job}.out"))
        if not state:
            note(run(f"sacct -X -j {arg} -P -o JobID,State,Elapsed,ExitCode"))
            return
        time.sleep(120)


if __name__ == "__main__":
    if sys.argv[1:] == ["pack"]:
        pack()
    elif sys.argv[1:] in (["submit"], ["monitor"]):
        try:
            deploy(action=submit if sys.argv[1] == "submit" else monitor)
        except Exception as exc:
            with (LOCAL / "status.log").open("a", encoding="utf8") as f:
                print("Formal error", type(exc).__name__, exc, file=f)
            raise
    else:
        raise SystemExit("pack / submit / monitor")
