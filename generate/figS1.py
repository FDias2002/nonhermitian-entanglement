"""Generate the phase-diagram data for Fig. S1."""
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / 'src'))
import model as m  # noqa: E402

m.DATA = str(root / 'data' / 'figS1')
Path(m.DATA).mkdir(exist_ok=True, parents=True)
m.compute(write_b=False, write_cd=True)
