"""Generate the crossover-map and 1% boundary data for Fig. 1."""
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / 'src'))
sys.path.insert(0, str(root / 'plot'))
from fig1 import stage  # noqa: E402
import map_grid  # noqa: E402

map_grid.DATA = str(root / "data" / "inputs")
map_grid.compute()
stage()
