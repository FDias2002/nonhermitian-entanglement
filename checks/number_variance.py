"""Verify the particle-number variance scaling law of Eq. (13) and Sec. S6B.

Checks delta V = Var(N_A) - V_m(ell) against (2 T_0 / pi^2) W(ell k_*) on the
annihilation path at ell = 1024 for r_0 in {0.3, 0.5, 0.75, 0.95} and x in {1, 8, 32}.
The manuscript reports relative deviations below 0.8% (between 4e-4 and 7.4e-3)
for 0.3 <= r_0 <= 0.95 and 1 <= x <= 32.
"""
import math
import os
import sys
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import idplib as L  # noqa: E402
from models import breaks_for, entropy_ev  # noqa: E402


def variance_at(r0, ell, x):
    ks = x / ell
    hk, _ = L.path_A(ks, r0)
    br = breaks_for(hk, 0.0, ks)
    _, nu = entropy_ev(hk, ell, br, k0=0.0, ks=ks)
    return float(np.sum(nu * (1.0 - nu)))


def main():
    ell = 1024
    r0s = (0.3, 0.5, 0.75, 0.95)
    xs = (1.0, 8.0, 32.0)
    rels = []
    for r0 in r0s:
        vm = variance_at(r0, ell, 0.0)
        t0 = 1.0 - r0 ** 2
        for x in xs:
            dv = variance_at(r0, ell, x) - vm
            pred = (2.0 * t0 / math.pi ** 2) * L.W(x)
            rel = abs(dv - pred) / abs(pred)
            rels.append(rel)
            print(f"r0={r0:4.2f}  x={x:4.1f}  dV={dv:.6f}  pred={pred:.6f}  rel_dev={rel:.4e}", flush=True)
    print(f"Range of relative deviations: {min(rels):.4e} to {max(rels):.4e}")
    if max(rels) >= 8e-3:
        raise SystemExit(f"FAIL: max relative deviation {max(rels):.4e} >= 0.8%")
    print("PASS")


if __name__ == "__main__":
    main()
