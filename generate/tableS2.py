"""Recompute the logarithmic coefficient and the constant by quadrature."""
import csv
from pathlib import Path
import sys
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
from sine_kernel import B_quad, upsilon_digamma
out = root / "data/tables/S2.csv"
out.parent.mkdir(exist_ok=True, parents=True)
with out.open("w", newline="") as stream:
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["r", "two_zeta", "Upsilon"])
    for r in [0, .1, .25, .5, .75, .9, .95]:
        writer.writerow([r, 2 * B_quad(r), upsilon_digamma(r)])
