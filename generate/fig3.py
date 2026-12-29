"""Generate the collapse curves and finite-size slope data for Fig. 3."""
import shutil
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / 'src'))
import collapse as m  # noqa: E402

m.DATA = str(root / 'data' / 'fig3')
Path(m.DATA).mkdir(exist_ok=True, parents=True)
m.extract()
m.compute_curves()
subprocess.run([sys.executable, str(root / "generate/figS5.py")], check=True)
for name in ("finite_size.csv", "limit.csv", "meta.json"):
    shutil.copyfile(root / "data/figS5" / name, Path(m.DATA) / name)
