"""Read-only transfer of the formal 01 outputs, checked against remote SHA256."""

import hashlib
import json
import re
import tarfile
import shutil
from v3_submit import HERE, LOCAL, deploy

DEST = LOCAL / "formal_01"


def collect(client, run, note):
    DEST.mkdir(exist_ok=True)
    manifest = run(
        HERE
        + "find checkpoints results logs jobs.txt contract.json manifest.sha256 train.sh -type f -exec sha256sum {} +"
    )
    expected = {}
    for line in manifest.splitlines():
        sha, name = line.split(None, 1)
        if not re.fullmatch(r"[A-Za-z0-9_./-]+", name) or ".." in name or name.startswith("/"):
            raise ValueError(name)
        expected[name] = sha
    (DEST / "remote_hashes.json").write_text(json.dumps(expected, indent=2))
    note(f"Inventory: {len(expected)} files")
    for kind in ("small", "errors", "weights", "resume"):

        def group(name):
            return (
                "errors"
                if name.endswith(".npz")
                else (
                    "weights"
                    if name.endswith("best.pt")
                    else "resume" if name.endswith(".pt") else "small"
                )
            )

        names = [n for n in expected if group(n) == kind]
        todo = []
        for name in names:
            path = DEST / name
            if not path.resolve().is_relative_to(DEST.resolve()):
                raise ValueError(name)
            if path.exists():
                with path.open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() == expected[name]:
                        continue
            todo.append(name)
        if todo:
            inp, out, err = client.exec_command(HERE + "tar -cf - --no-recursion -T -", timeout=300)
            inp.write("\n".join(todo) + "\n")
            inp.flush()
            inp.channel.shutdown_write()
            with tarfile.open(fileobj=out, mode="r|", bufsize=1024 * 1024) as tar:
                for member in tar:
                    if not member.isfile() or member.name not in todo:
                        raise ValueError(member.name)
                    path = DEST / member.name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = path.with_suffix(path.suffix + ".partial")
                    with tmp.open("wb") as f:
                        shutil.copyfileobj(tar.extractfile(member), f, 1024 * 1024)
                    with tmp.open("rb") as f:
                        if hashlib.file_digest(f, "sha256").hexdigest() != expected[member.name]:
                            raise ValueError(member.name)
                    tmp.replace(path)
                    todo.remove(member.name)
            out.read()
            if out.channel.recv_exit_status() or todo:
                raise RuntimeError(err.read()[:500])
        note(f"Verified {kind}: {len(names)} files")
    note("Formal results retrieved")


if __name__ == "__main__":
    try:
        deploy(action=collect)
    except Exception as exc:
        with (LOCAL / "status.log").open("a", encoding="utf8") as f:
            print("Transfer error", type(exc).__name__, exc, file=f)
        raise
