"""Generate the data for Fig. 2 (Bloch spectrum and annihilation decay rates)."""
import shutil
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / 'src'))
import model as m  # noqa: E402

m.DATA = str(root / 'data' / 'fig2')
Path(m.DATA).mkdir(exist_ok=True, parents=True)
m.compute(write_b=True, write_cd=False)
subprocess.run([sys.executable, str(root / "generate/figS2.py")], check=True)
for path in ("panel_a_gapped.csv", "spectra/panel_e_A.csv"):
    shutil.copyfile(root / "data/figS2" / path, Path(m.DATA) / Path(path).name)
