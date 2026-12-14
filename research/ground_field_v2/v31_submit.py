"""v3.1 deployment in a new private run. Reuse only the pinned pre-2020 archive."""

import io, tarfile, hashlib, time, sys
from tongji_v3 import ROOT, RUN, REPO, LOCAL, JOB, digest, deploy

NEW = ROOT + "/runs/20261214_ground_field_v31_01"
BUNDLE = LOCAL / "v31.tar.gz"
HERE = f'cd {NEW}; test "$(pwd -P)" = {NEW}; test -O .; '
SCRIPT = (
    JOB.split('"$py" -c')[0]
    .replace(RUN, NEW)
    .replace("00:15:00", "12:00:00")
    .replace("ZSY_GF3_check", "ZSY_GF31")
    .replace("$RUN/src", "$RUN/src:$RUN")
    .replace("24G", "40G")
    + """
sha256sum -c manifest.sha256 --quiet
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec "$py" -u research/ground_field_v2/v31_formal.py "$1" large
"""
)


def build():
    import importlib.metadata as metadata, threadpoolctl

    files = {
        "train31.sh": SCRIPT.encode(),
        "threadpoolctl.py": open(threadpoolctl.__file__, "rb").read(),
    }
    files["threadpoolctl.LICENSE"] = next(
        k.locate().read_bytes()
        for k in metadata.files("threadpoolctl")
        if str(k).endswith("licenses/LICENSE")
    )
    for suffix in [
        "formal",
        "terrain",
        "meteo",
        "expand",
        "signal",
        "heads",
        "smooth",
        "calibration",
    ]:
        name = f"research/ground_field_v2/v31_{suffix}.py"
        files[name] = (REPO / name).read_bytes()
    for name in ["v3", "data", "model", "sobolev"]:
        k = f"src/gnss_field/ground_field/{name}.py"
        files[k] = (REPO / k).read_bytes()
    for f in [
        LOCAL / "formal_01" / "contract.json",
        LOCAL.parent / "v31_calibration" / "formal_design.npz",
        *[
            LOCAL / "formal_01" / "checkpoints" / f"space_off_mean_{s}" / "best.pt"
            for s in (17, 42)
        ],
    ]:
        files[f.relative_to(REPO).as_posix()] = f.read_bytes()
    files["manifest.sha256"] = "".join(
        f"{hashlib.sha256(v).hexdigest()}  {k}\n" for k, v in files.items()
    ).encode()
    with tarfile.open(BUNDLE, "w:gz") as tar:
        for k, v in files.items():
            info = tarfile.TarInfo(k)
            info.mode = 0o600
            info.size = len(v)
            tar.addfile(info, io.BytesIO(v))
    (LOCAL / "v31.sha256").write_text(digest(BUNDLE))
    print(digest(BUNDLE), BUNDLE.stat().st_size)


def monitor(client, run, note):
    ids = run(HERE + "cat jobs.txt").split()
    assert ids and all(x.isdigit() for x in ids)
    for _ in range(1440):
        state = run(HERE + f"squeue -h -j {','.join(ids)} -o '%i %T %M %R' || true")
        report = run(
            HERE
            + 'for f in logs/*.out logs/*.err; do if test -s "$f"; then echo "$f"; tail -n 4 "$f"; fi; done'
        )
        if not state:
            report += run(
                HERE + f"sacct -X -j {','.join(ids)} -P -o JobID,State,Elapsed,ExitCode"
            )
        (LOCAL / "v31.live").write_text(
            time.strftime("%F %T") + "\n" + state + "\n" + report, encoding="utf8"
        )
        if (
            not state
            and "COMPLETED" in report
            or "FAILED" in report
            or "Traceback" in report
        ):
            break
        time.sleep(10 if _ < 20 else 60)


def submit(client, run, note):
    sha = (LOCAL / "v31.sha256").read_text().strip()
    assert digest(BUNDLE) == sha
    src = (LOCAL / "sha256.txt").read_text().strip()
    assert len(src) == 64 and src.isalnum()
    note(
        run(
            f'cd {RUN}; test "$(pwd -P)" = {RUN}; test -O .; test ! -L dev.tar.gz; echo "{src}  dev.tar.gz" | sha256sum -c -'
        )
    )
    run(f'cd {ROOT}/runs; test "$(pwd -P)" = {ROOT}/runs; test -O .; mkdir -m700 {NEW}')
    run(HERE + "mkdir cache logs tmp experiments experiments/us")
    with client.open_sftp() as ftp:
        ftp.put(str(BUNDLE), NEW + "/release.tar.gz", confirm=True)
    note(
        run(
            HERE
            + f'echo "{sha}  release.tar.gz" | sha256sum -c -; tar --no-same-owner -xzf {RUN}/dev.tar.gz; tar --no-same-owner -xzf release.tar.gz; sha256sum --quiet -c manifest.sha256; bash -n train31.sh; PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD" PYTHONNOUSERSITE=1 "$HOME/.conda/envs/ZhouSiyu/bin/python" -c "from research.ground_field_v2.v31_formal import validate; validate();print(123)" large; sbatch --test-only --chdir="$PWD" train31.sh 17'
        )
    )
    prev = None
    for seed in (17, 42):
        dep = f"--dependency=afterok:{prev} --kill-on-invalid-dep=yes" if prev else ""
        prev = run(
            HERE
            + f"sbatch --parsable {dep} --chdir={NEW} -J ZSY31s{seed} -o {NEW}/logs/%j.out -e {NEW}/logs/%j.err train31.sh {seed}"
        ).split(";")[0]
        assert prev.isdigit(), prev
        note(f"v31 seed={seed} job={prev}")
        run(HERE + f"echo {prev} >> jobs.txt")
    monitor(client, run, note)


if __name__ == "__main__":
    if sys.argv[1:] == ["pack"]:
        build()
    elif sys.argv[1:] == ["submit"]:
        deploy(action=submit)
    elif sys.argv[1:] == ["monitor"]:
        deploy(action=monitor)
