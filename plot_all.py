"""Replot all ten figures using the local numerical data."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    env = dict(os.environ, MPLBACKEND="Agg")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = "1"
    for script in sorted((ROOT / "plot").glob("fig*.py")):
        print(f"Rendering {script.stem}", flush=True)
        subprocess.run([sys.executable, str(script)], env=env, check=True)
