#!/usr/bin/env python3
"""Generate cached three-band lattice-collapse data for Fig. S3.

Model (basis a, b, e):
  H_k = [[-2 J cos k,        t_k,             g' exp(i phi)],
         [t_k^*,             Delta - i kappa, g            ],
         [g' exp(-i phi),    g,               E_e - i kappa_e]]
with t_k = Omega (1 + eta exp(i (theta - k))).

Two fermions per unit cell occupy the two right eigenvectors with the smallest
decay rates -Im E.  Near the merging point (Delta_c, k_0), the effective
projector overlap r_eff governs the universal scaling collapse of delta S onto
G_{r_eff}(x), rather than the bare right-eigenvector overlap r_right.

Output: ROOT/data/figS3/threeband.npz
"""
import os
import sys
import time
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
sys.dont_write_bytecode = True

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq, minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "figS3"
OUT_PATH = DATA_DIR / "threeband.npz"

# Three-band model parameters
J = 1.0
OM = 1.0
ETA = 0.5
THETA = 0.0
KAPPA = 2.0
E_E = -1.0
KAPPA_E = 0.8
G = 1.0
GP = 0.5
PHI_E = np.pi / 2


def Hk(k, D):
    k = np.atleast_1d(np.asarray(k))
    H = np.zeros(k.shape + (3, 3), dtype=complex)
    t = OM * (1.0 + ETA * np.exp(1j * (THETA - k)))
    tc = OM * (1.0 + ETA * np.exp(-1j * (THETA - k)))
    H[..., 0, 0] = -2.0 * J * np.cos(k)
    H[..., 0, 1] = t
    H[..., 1, 0] = tc
    H[..., 0, 2] = GP * np.exp(1j * PHI_E)
    H[..., 2, 0] = GP * np.exp(-1j * PHI_E)
    H[..., 1, 1] = D - 1j * KAPPA
    H[..., 1, 2] = H[..., 2, 1] = G
    H[..., 2, 2] = E_E - 1j * KAPPA_E
    return H


def eigs(k, D):
    E, V = np.linalg.eig(Hk(k, D))
    order = np.argsort(-E.imag, axis=-1)  # ascending decay rate -Im(E)
    E = np.take_along_axis(E, order, -1)
    V = np.take_along_axis(V, order[..., None, :], -1)
    V = V / np.linalg.norm(V, axis=-2, keepdims=True)
    return E, V


def pair_D(k, D):
    """Signed decay-rate difference of bands (1, 2), labelled by real part.

    Positive values mean the lower-Re member has the larger decay rate.
    """
    E, _ = eigs(k, D)
    pair = E[..., 1:]
    lo = np.where(pair[..., 0].real < pair[..., 1].real, pair[..., 0], pair[..., 1])
    hi = np.where(pair[..., 0].real < pair[..., 1].real, pair[..., 1], pair[..., 0])
    return (-lo.imag) - (-hi.imag)


def proj_sym(k, D):
    _, V = eigs(k, D)
    W = V[..., :, :2]
    gram = np.swapaxes(W.conj(), -1, -2) @ W
    return W @ np.linalg.inv(gram) @ np.swapaxes(W.conj(), -1, -2)


def proj_branch(k, D, branch):
    """Select band 0 + higher-Re ('out') or lower-Re ('in') of bands {1, 2}."""
    E, V = eigs(k, D)
    pair = E[..., 1:]
    idx_hi = np.where(pair[..., 0].real >= pair[..., 1].real, 1, 2)
    idx_lo = 3 - idx_hi
    idx2 = idx_hi if branch == "out" else idx_lo
    v0 = V[..., :, 0]
    v1 = np.take_along_axis(V, idx2[..., None, None], axis=-1)[..., 0]
    W = np.stack([v0, v1], axis=-1)
    gram = np.swapaxes(W.conj(), -1, -2) @ W
    return W @ np.linalg.inv(gram) @ np.swapaxes(W.conj(), -1, -2)


def proj_out_global(k, D, km, kp):
    """Analytic 2pi-periodic continuation of the outside projector across [km, kp]."""
    k = np.asarray(k)
    kw = (k + np.pi) % (2.0 * np.pi) - np.pi
    inside = (kw >= km) & (kw <= kp)
    P = proj_sym(k, D)
    if np.any(inside):
        P[inside] = proj_branch(k[inside], D, "out")
    return P


def h_vn(v):
    v = np.asarray(v, dtype=float)
    out = np.zeros_like(v)
    m = (v > 0.0) & (v < 1.0)
    vm = v[m]
    out[m] = -vm * np.log(vm) - (1.0 - vm) * np.log1p(-vm)
    return out


def nu_map(g, r):
    return 0.5 * (1.0 - np.sqrt(np.clip(1.0 - 4.0 * (1.0 - r * r) * g * (1.0 - g), 0.0, None)))


def G_vn(x, r, n=None):
    if n is None:
        n = int(max(80, 2 * x + 80))
    z, w = leggauss(n)
    u = 0.5 * x * (z + 1.0)
    w = 0.5 * x * w
    d = u[:, None] - u[None, :]
    Kmat = np.sinc(d / np.pi) / np.pi
    sw = np.sqrt(w)
    gm = np.clip(np.linalg.eigvalsh(sw[:, None] * Kmat * sw[None, :]), 0.0, 1.0)
    return 2.0 * float(np.sum(h_vn(nu_map(gm, r))))


def block_toeplitz(C):
    ell = C.shape[0]
    i = np.arange(ell)
    d = i[:, None] - i[None, :]
    A = np.where(
        (d >= 0)[..., None, None],
        C[np.abs(d)],
        np.conj(np.swapaxes(C[np.abs(d)], -1, -2)),
    )
    return A.transpose(0, 2, 1, 3).reshape(3 * ell, 3 * ell)


def entropy(CA):
    return float(np.sum(h_vn(np.linalg.eigvalsh(CA))))


def coeffs_merged_fft(D, ell, Nk=2**14):
    k = 2.0 * np.pi * np.arange(Nk) / Nk
    return np.fft.ifft(proj_sym(k, D), axis=0)[:ell]


def coeffs_window_exact(D, ell, km, kp, Nk_smooth=8192):
    """Exact Fourier blocks by splitting the analytic continuation (FFT) and [km, kp] jump (GL)."""
    k = 2.0 * np.pi * np.arange(Nk_smooth) / Nk_smooth
    C_out = np.fft.ifft(proj_out_global(k, D, km, kp), axis=0)[:ell]
    npan = max(4, int(np.ceil((kp - km) * ell / 10.0)))
    z, w = leggauss(24)
    edges = np.linspace(km, kp, npan + 1)
    h = np.diff(edges)
    kq = (edges[:-1, None] + 0.5 * h[:, None] * (z[None, :] + 1.0)).ravel()
    wq = (0.5 * h[:, None] * w[None, :]).ravel()
    dP = (proj_branch(kq, D, "in") - proj_branch(kq, D, "out")).reshape(len(kq), 9)
    n = np.arange(ell)
    C_in = np.zeros((ell, 9), dtype=complex)
    chunk = 2048
    for s in range(0, len(kq), chunk):
        Eph = np.exp(1j * np.outer(n, kq[s : s + chunk])) * (wq[s : s + chunk] / (2.0 * np.pi))[None, :]
        C_in += Eph @ dP[s : s + chunk]
    return C_out + C_in.reshape(ell, 3, 3)


def S_merged(ell, D, Nk=2**14):
    return entropy(block_toeplitz(coeffs_merged_fft(D, ell, Nk=Nk)))


def S_window(ell, D, km, kp, Nk_smooth=8192):
    return entropy(block_toeplitz(coeffs_window_exact(D, ell, km, kp, Nk_smooth=Nk_smooth)))


def reff_at(k, D, occ_branch_outside):
    """Return (r_eff, r_right, r_left) for the exchanged pair at (k, D)."""
    E, V = np.linalg.eig(Hk(k, D)[0])
    order = np.argsort(-E.imag)
    E, V = E[order], V[:, order]
    V = V / np.linalg.norm(V, axis=0)
    Wl = np.linalg.inv(V).conj().T
    lo, hi = sorted([1, 2], key=lambda j: E[j].real)
    ip, im = (lo, hi) if occ_branch_outside == "lo" else (hi, lo)

    def proj(W):
        gram = W.conj().T @ W
        return W @ np.linalg.inv(gram) @ W.conj().T

    P = proj(V[:, [0, ip]])
    Q = proj(V[:, [0, im]])
    r_eff = float(np.sqrt(np.trace(P @ Q).real - 1.0))
    r_right = float(abs(np.vdot(V[:, ip], V[:, im])))
    r_left = float(abs(np.vdot(Wl[:, ip], Wl[:, im])) / (np.linalg.norm(Wl[:, ip]) * np.linalg.norm(Wl[:, im])))
    return r_eff, r_right, r_left


def find_merging_point():
    def f(k, D):
        return float(pair_D(k, D)[0])

    def dmin(D):
        res = minimize_scalar(lambda k: f(k, D), bounds=(-0.4, 0.5), method="bounded", options={"xatol": 1e-12})
        return float(res.x), float(res.fun)

    Dc = float(brentq(lambda D: dmin(D)[1], -1.95, -1.90, xtol=1e-15, rtol=1e-15))
    k0_init = dmin(Dc)[0]
    h = 1e-5
    k0 = float(brentq(lambda k: (f(k + h, Dc) - f(k - h, Dc)) / (2.0 * h), k0_init - 0.01, k0_init + 0.01, xtol=1e-14))
    occ = "hi" if f(k0 + 0.2, Dc) > 0.0 else "lo"
    r_eff, r_right, r_left = reff_at(k0, Dc, occ)
    return Dc, k0, r_eff, r_right, r_left


def idps(D):
    def f(k):
        return float(pair_D(k, D)[0])

    res = minimize_scalar(f, bounds=(-0.5, 0.6), method="bounded", options={"xatol": 1e-13})
    ke = float(res.x)
    dl = 0.05
    while f(ke - dl) <= 0.0 and dl < 2.5:
        dl *= 1.5
    dr = 0.05
    while f(ke + dr) <= 0.0 and dr < 2.5:
        dr *= 1.5
    km = float(brentq(f, ke - dl, ke, xtol=1e-15, rtol=1e-15))
    kp = float(brentq(f, ke, ke + dr, xtol=1e-15, rtol=1e-15))
    return km, kp


def D_of_kstar(ks, Dc):
    def g(s):
        km, kp = idps(Dc + s * s)
        return 0.5 * (kp - km) - ks

    s_hi = 0.1
    while g(s_hi) < 0.0 and s_hi < 1.5:
        s_hi *= 1.5
    s = float(brentq(g, 1e-7, s_hi, xtol=1e-15, rtol=1e-15))
    return Dc + s * s


def main():
    Dc, k0, r_eff, r_right, r_left = find_merging_point()
    print(f"Merging point: Dc={Dc:.10f}, k0={k0:.8f}, r_eff={r_eff:.8f}, r_right={r_right:.8f}", flush=True)

    ells_all = (32, 64, 128, 256, 512, 1024)
    Sm = {}
    for ell in ells_all:
        t0 = time.time()
        Sm[ell] = S_merged(ell, Dc)
        print(f"  S_merged(ell={ell:4d}) = {Sm[ell]:.10f} ({time.time() - t0:.1f}s)", flush=True)

    targets = []
    for ell in ells_all:
        for x in (0.1, 0.3, 1.0, 3.0, 10.0, 30.0):
            targets.append((ell, x))
    for ell in (256, 512, 1024):
        for x in (50.0, 100.0):
            targets.append((ell, x))

    rows = []
    for ell, x in targets:
        t0 = time.time()
        ks = x / ell
        D = D_of_kstar(ks, Dc)
        km, kp = idps(D)
        ks_act = 0.5 * (kp - km)
        S = S_window(ell, D, km, kp)
        dS = S - Sm[ell]
        xa = ell * ks_act
        Ge = G_vn(xa, r_eff)
        Gr = G_vn(xa, r_right)
        rows.append([ell, x, ks_act, dS, dS - Ge, (dS - Ge) / ks_act, dS - Gr])
        print(
            f"  ell={ell:4d} x={x:5.1f} k*={ks_act:.4e} dS={dS:.6f} R_eff={dS - Ge:+.4e} ({time.time() - t0:.1f}s)",
            flush=True,
        )

    rows = np.asarray(rows, dtype=float)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUT_PATH,
        rows=rows,
        Dc=np.float64(Dc),
        k0=np.float64(k0),
        r_eff=np.float64(r_eff),
        r_right=np.float64(r_right),
        r_left=np.float64(r_left),
        ells_merged=np.array(ells_all, dtype=int),
        S_merged=np.array([Sm[ell] for ell in ells_all], dtype=float),
    )
    print(f"Saved {OUT_PATH} ({rows.shape[0]} rows)")


if __name__ == "__main__":
    main()
