"""Start probability training only after the full mechanism queue and audit."""

from pathlib import Path
import subprocess, sys, time, json

here = Path(__file__).resolve().parent
root = Path("artifacts/ground_field_v2/p9_history")
expected = {
    f"{a}_{s}"
    for a in ["h1", "h3", "h6", "h24", "h72", "currentnet", "adaptive"]
    for s in [17, 42]
}
while not all((root / f / "done").exists() for f in expected):
    if (root / "train.err").stat().st_size or time.time() - (
        root / "train.log"
    ).stat().st_mtime > 600:
        raise RuntimeError("Inspect P9 before resuming")
    time.sleep(20)
for name in expected:
    steps = [
        json.loads(x) for x in (root / name / "log.jsonl").read_text().splitlines()
    ]
    assert steps[-1]["step"] == 40000 or steps[-1]["wait"] == 4
for script in ["compare.py", "strata.py", "test_process.py"]:
    subprocess.run([sys.executable, str(here / script)], check=True)
subprocess.run([sys.executable, "-u", str(here / "probtrain.py"), "run"], check=True)
