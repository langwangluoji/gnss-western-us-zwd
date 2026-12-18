from pathlib import Path
import subprocess,sys,time
folder=Path(__file__).parent
out=Path("artifacts/ground_field_v2/v58_transfer")
while not (out/"eu_joint_42.npy").exists():
    time.sleep(20)
subprocess.run([sys.executable,"-u",str(folder/"compare58.py")],check=True)
