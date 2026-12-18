import os, sys, subprocess
from pathlib import Path

base = Path(__file__).resolve().parent
os.environ["PYTHONPATH"] = os.pathsep.join(["src", "."])
for step in ("train56", "eval56", "paired56"):
    print(step, flush=True)
    subprocess.run([sys.executable, "-u", str(base / (step + ".py"))], check=True)
print("COMPLETE", flush=True)
