"""Build a development-only release; interactive SSH deployment runs one GPU smoke job."""

import getpass
import hashlib
import io
import json
import csv
from pathlib import Path
import re
import shlex
import socket
import sys
import tarfile
import time

REPO = Path(__file__).resolve().parents[2]
LOCAL = REPO / "artifacts/ground_field_v2/tongji_v3"
ARCHIVE = LOCAL / "dev.tar.gz"
ROOT = "/share/home/u23114/tj23114/packages/dachuang_ztd/ZhouSiyu_DF_GAN_20261117"
RUN = ROOT + "/runs/20261212_ground_field_v3_01"
JOB = """#!/bin/bash
#SBATCH --job-name=ZSY_GF3_check
#SBATCH --partition=A800
#SBATCH --gres=gpu:a800:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:15:00
set -euo pipefail
umask 077
export RUN=__RUN__
test "$(pwd -P)" = "$RUN"
export PYTHONPATH="$RUN/src" PYTHONNOUSERSITE=1 PYTHONPYCACHEPREFIX="$RUN/cache/py"
export TMPDIR="$RUN/tmp" XDG_CACHE_HOME="$RUN/cache" TORCH_HOME="$RUN/cache/torch"
export TRITON_CACHE_DIR="$RUN/cache/triton" TORCHINDUCTOR_CACHE_DIR="$RUN/cache/inductor"
export CUDA_CACHE_PATH="$RUN/cache/cuda" PIP_CACHE_DIR="$RUN/cache/pip" CONDA_PKGS_DIRS="$RUN/cache/conda"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
py="$HOME/.conda/envs/ZhouSiyu/bin/python"
"$py" -c 'import torch,numpy,pandas; print(torch.__version__,torch.cuda.get_device_name(0)); assert torch.cuda.is_available()'
"$py" -u research/ground_field_v2/v3_smoke.py
test -s experiments/us/20261212_station_graph/smoke.json
""".replace(
    "__RUN__", RUN
)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pack():
    import numpy as np

    LOCAL.mkdir(parents=True, exist_ok=True)
    base = Path("artifacts/ground_field_v2")
    data = base / "data_v1"
    protocol = base / "refinement_v4_backbone/protocol.json"
    split = json.loads((REPO / protocol).read_bytes())["split"]
    split = {k: split[k] for k in ("fit", "calibration", "layouts")}
    assert len(split["fit"]) == 908 and len(split["calibration"]) == 120
    hours = np.load(REPO / data / "hours.npy")
    assert len(hours) == 35064 and np.all(np.diff(hours) == 1)
    assert hours[-1] == np.datetime64("2019-12-31T23", "h").astype(int)
    with tarfile.open(ARCHIVE, "w:gz", compresslevel=1) as tar:

        def put(path, content):
            info = tarfile.TarInfo(str(path).replace(chr(92), "/"))
            info.size = len(content)
            info.mode = 0o600
            tar.addfile(info, io.BytesIO(content))

        for name in [
            "src/gnss_field/__init__.py",
            "research/ground_field_v2/v3_smoke.py",
            *["src/gnss_field/ground_field/" + x + ".py" for x in ("v3", "data", "model", "sobolev")],
        ]:
            put(name, (REPO / name).read_bytes())
        for name in ("train.npy", "dev.npy", "hours.npy", "normalization.json"):
            f = REPO / data / name
            if name.endswith(".npy"):
                assert len(np.load(f, mmap_mode="r")) == len(hours)
            tar.add(f, arcname=(data / name).as_posix(), recursive=False)
        buf = io.BytesIO()
        with np.load(REPO / data / "geometry.npz") as geo:
            with (REPO / data / "split.csv").open(encoding="utf-8-sig") as f:
                groups = {
                    r["station"]: int(r["physical_group"])
                    for r in csv.DictReader(f)
                    if r["role"] in ("train", "dev")
                }
            assert np.array_equal([groups[i] for i in geo["train_ids"]], geo["train_groups"])
            dev_groups = np.asarray([groups[i] for i in geo["dev_ids"]])
            assert not np.intersect1d(dev_groups, geo["train_groups"]).size
            np.savez(
                buf,
                dev_groups=dev_groups,
                **{
                    k: geo[k]
                    for k in (
                        "train",
                        "train_ids",
                        "train_groups",
                        "dev",
                        "dev_ids",
                    )
                },
            )
        put(data / "geometry.npz", buf.getvalue())
        put(protocol, json.dumps({"split": split}).encode())
        put("smoke.sh", JOB.encode())
    with tarfile.open(ARCHIVE) as tar:
        for item in tar:
            assert item.isfile() and not item.name.startswith("/") and ".." not in item.name
            assert "test" not in item.name and "2020" not in item.name
            if item.name.endswith(".py"):
                compile(tar.extractfile(item).read(), item.name, "exec")
    sha = digest(ARCHIVE)
    (LOCAL / "sha256.txt").write_text(sha)
    print(ARCHIVE.stat().st_size, sha)


def deploy(resume=None, *, action=None):
    import paramiko

    if not sys.stdin.isatty():
        raise RuntimeError("Interactive console required")
    log = LOCAL / "status.log"

    def note(msg):
        print(msg, flush=True)
        with log.open("a", encoding="utf8") as f:
            print(time.strftime("%F %T"), msg, file=f)

    sha = (LOCAL / "sha256.txt").read_text()
    if digest(ARCHIVE) != sha:
        raise RuntimeError("Local checksum mismatch")
    with paramiko.SSHClient() as client:
        client.load_system_host_keys(str(Path.home() / ".ssh/known_hosts"))
        client.set_missing_host_key_policy(paramiko.RejectPolicy())
        note("Waiting for Tongji SSH login (no password storage)")
        password = getpass.getpass("Tongji SSH password: ")
        connection = socket.create_connection(("logini.tongji.edu.cn", 10022), timeout=6)
        connection.settimeout(None)
        client.connect(
            "logini.tongji.edu.cn",
            port=10022,
            username="u23114",
            password=password,
            sock=connection,
            allow_agent=False,
            look_for_keys=False,
            timeout=15,
            auth_timeout=45,
        )
        del password
        note("Logged in. Checking project and scheduler")
        client.get_transport().set_keepalive(30)

        def run(command):
            _, out, err = client.exec_command(
                "bash -lc " + shlex.quote("set -eu; umask 077; " + command), timeout=240
            )
            result = out.read().decode(errors="replace").strip()
            error = err.read().decode(errors="replace").strip()
            if out.channel.recv_exit_status():
                raise RuntimeError(command + " " + error[-600:])
            return result

        here = f'cd {RUN}; test "$(pwd -P)" = {RUN}; '
        if action is not None:
            return action(client,run,note)
        if resume is not None:
            job = resume
            if not re.fullmatch("[0-9]+", job) or not re.search(
                r"Submitted smoke job " + job + r"$", log.read_text(encoding="utf8"), re.M
            ):
                raise ValueError("Missing local receipt")
            run(here + "test -O .")
            note("Monitoring existing job " + job)
        else:
            note(
                run(
                    f'cd {ROOT}; test "$(pwd -P)" = {ROOT}; test "$(realpath runs)" = {ROOT}/runs; '
                    "test -O . && test -O runs && test -w runs || exit 1; pwd -P; df -Pk .; "
                    'test -x "$HOME/.conda/envs/ZhouSiyu/bin/python"; sinfo -h -p A800 -o "%P %a %G"'
                )
            )
            info = run('sinfo -h -p A800 -o "%a %G"')
            if not any(
                line.startswith("up ") and "gpu:a800:" in line.lower() for line in info.splitlines()
            ):
                raise RuntimeError("Check A800 partition configuration")
            note(
                run(
                    f'cd {ROOT}; ls -ld runs; ls -1 runs; if test -d results && test "$(realpath results)" = {ROOT}/results; then ls -1 results; fi'
                )
            )
            run(f"mkdir -m 700 {RUN}")
            run(
                here
                + "mkdir cache tmp logs checkpoints results experiments; mkdir -p experiments/us/20261212_station_graph"
            )
            note("Created " + RUN + "; uploading verified dev bundle")
            with client.open_sftp() as ftp:
                ftp.put(str(ARCHIVE), RUN + "/dev.tar.gz", confirm=True)
            note(
                run(
                    here
                    + f'echo "{sha}  dev.tar.gz" | sha256sum -c -; tar --no-same-owner -xzf dev.tar.gz; bash -n smoke.sh'
                )
            )
            job = run(
                here
                + f"sbatch --parsable --chdir={RUN} -o {RUN}/logs/%j.out -e {RUN}/logs/%j.err smoke.sh"
            ).split(";")[0]
            if not re.fullmatch("[0-9]+", job):
                raise RuntimeError("Unrecognized scheduler receipt " + job)
            note("Submitted smoke job " + job)
        last = None
        for _ in range(180):
            state = run(f"squeue -h -j {job} -o %T || true")
            if state and state != last:
                note("Job " + job + " " + state)
                last = state
            if not state:
                note(
                    run(
                        here
                        + f"tail -n 20 logs/{job}.out logs/{job}.err; sacct -n -j {job} -o JobID,State,ExitCode"
                    )
                )
                result = run(here + "cat experiments/us/20261212_station_graph/smoke.json")
                report = json.loads(result)
                if report["device"] != "cuda" or len(report["variants"]) != 2:
                    raise RuntimeError("Remote smoke incomplete")
                (LOCAL / "remote_smoke.json").write_text(result, encoding="utf8")
                note("GPU smoke report retrieved")
                return
            time.sleep(20)
        note("Job still queued or running. No cancellation.")


if __name__ == "__main__":
    if sys.argv[1:] == ["pack"]:
        pack()
    elif sys.argv[1:] == ["deploy"] or (len(sys.argv) == 3 and sys.argv[1] == "monitor"):
        try:
            deploy(sys.argv[2] if len(sys.argv) == 3 else None)
        except Exception as e:
            with (LOCAL / "status.log").open("a", encoding="utf8") as f:
                print(type(e).__name__, str(e), file=f)
            raise
    else:
        raise SystemExit("Choose pack, deploy or monitor JOB_ID")
