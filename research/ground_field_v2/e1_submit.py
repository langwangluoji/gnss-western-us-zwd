"""Reuse the v3 digest checks and serial Slurm dependencies in a new run."""

import sys
import v3_submit as v3

v3.NEW = v3.ROOT + "/runs/20261214_e1_time_01"
v3.HERE = f'cd {v3.NEW}; test "$(pwd -P)" = {v3.NEW}; test -O .; '
v3.PLAN = [(p, s) for p in range(3) for s in (17, 42)]
v3.BUNDLE = v3.LOCAL / "e1" / "formal.tar.gz"
v3.SCRIPT = v3.SCRIPT.replace(
    v3.ROOT + "/runs/20261212_ground_field_v3_formal_01", v3.NEW
).replace("v3_train.py", "e1_train.py")
assert v3.NEW in v3.SCRIPT and "e1_train.py" in v3.SCRIPT
submit = v3.submit
if __name__ == "__main__":
    if sys.argv[1:] == ["pack"]:
        v3.BUNDLE.parent.mkdir(exist_ok=True)
        v3.pack(
            (
                "research/ground_field_v2/e1_train.py",
                "src/gnss_field/ground_field/evolution.py",
            )
        )
    elif sys.argv[1:] in (["monitor"], ["submit"]):
        v3.deploy(action=submit if sys.argv[1] == "submit" else v3.monitor)
    else:
        raise SystemExit("pack / submit / monitor")
