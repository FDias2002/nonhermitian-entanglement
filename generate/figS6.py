#!/usr/bin/env python3
"""Generate the cached correlation and block-entropy relaxation data for Fig. S6.

Writes data/figS6/results.npz and data/figS6/sweep.npz.
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
import simulate

simulate.main()
from simulate import model_params, bloch_quantities, MomentumRingSimulator  # noqa: E402

p = model_params(r0=0.5, theta=np.pi / 2)
D, kappa, theta = p["D"], p["kappa"], p["theta"]
ELL = 32
Dt = np.geomspace(0.1, 1e5, 61)
t = Dt / D
cases = [("kstar", k) for k in (0.4, 0.2, 0.1, 0.05)] + [("merge", 0.0)] + [("q", q) for q in (0.05, 0.1, 0.2, 0.4)]

# ring size: no wrap-around of the relative phase exp(2 i lam_k t) within t_max
ks = np.linspace(-np.pi, np.pi, 200001)
vmax = 0.0
for kind, x in cases:
    Delta = -2 * np.cos(x) if kind == "kstar" else (-2.0 if kind == "merge" else -2 * np.cosh(x))
    _, _, lam = bloch_quantities(ks, Delta, kappa, theta)
    smooth = np.abs(np.diff(lam)) < 50 * (ks[1] - ks[0])
    vmax = max(vmax, np.max(np.abs(np.diff(2 * np.real(lam))[smooth])) / (ks[1] - ks[0]))
L = int(2 ** np.ceil(np.log2(2 * vmax * t[-1])))


def k_commensurate(k, L):
    """Put k_* exactly midway between twisted ring momenta 2 pi (m+1/2)/L, for L, L/2 and L/4."""
    return 2 * np.pi * 4 * round(k * L / (2 * np.pi * 4)) / L


out = {"Dt": Dt, "ell": ELL, "D": D, "L": L, "vmax": vmax}
for kind, x in cases:
    if kind == "kstar":
        out[f"kstar_eff_{x:.2f}"] = k_commensurate(x, L)
    Delta = -2 * np.cos(k_commensurate(x, L)) if kind == "kstar" else (-2.0 if kind == "merge" else -2 * np.cosh(x))
    t0 = time.time()
    sim = MomentumRingSimulator(L, Delta, kappa, theta)
    Sinf = sim.entropies_at_t(np.inf, [ELL])[ELL]
    dS = np.array([sim.entropies_at_t(tt, [ELL])[ELL] - Sinf for tt in t])
    key = f"{kind}_{x:.2f}"
    out[key] = dS
    print(f"{key}: S_inf={Sinf:.6f}, dS(first,last)=({dS[0]:.3e},{dS[-1]:.3e}), {time.time()-t0:.1f}s", flush=True)
(HERE.parent / "data" / "figS6").mkdir(exist_ok=True)
np.savez(HERE.parent / "data" / "figS6" / "sweep.npz", **out)
