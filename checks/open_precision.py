"""Arbitrary-precision open-chain entropy check (Sec. S6C of the Supplemental Material).

Eliminates the lossy apex sites b_j to obtain a tridiagonal secular equation for a_j,
refines all 2L eigenvalues of H_eff by Aberth iteration in arbitrary precision (mpmath),
reconstructs the L slowest-decaying right eigenvectors by forward recursion, and computes
the central 2-cell correlation block C_A = B (V^dag V)^{-1} B^dag via Cholesky factorization
of the Gram matrix.

Default run checks L = 64, 72, 88 at k_* = 0.5, r_0 = 0.5, theta = pi/2 (~20 s total):
  L = 64: S(2) = 1.090812783033 (manuscript: 1.091)
  L = 72: S(2) = 1.016200387987 (near lower end of reported 1.01-1.18 variation)
  L = 88: S(2) = 1.171795201721 (near upper end of reported 1.01-1.18 variation)
"""
import argparse
import os
import time

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import mpmath as mp
import numpy as np


def obc_central_entropy(L, r0=0.5, kstar=0.5, q=0.0, flux=True, ell=2, dps=60):
    """Compute central ell-cell von Neumann entropy of an open sawtooth chain in dps-digit arithmetic."""
    t0 = time.time()
    mp.mp.dps = dps
    s = mp.mpc(0, mp.mpf("0.5")) if flux else mp.mpc(mp.mpf("0.5"), 0)
    s2 = abs(s) ** 2
    t0_abs = abs(1 + s)
    D = -2 * mp.cos(mp.mpf(str(kstar))) if kstar > 0 else -2 * mp.cosh(mp.mpf(str(q)))
    kap = 2 * mp.mpf(str(r0)) * t0_abs

    # Similarity-transformed double-precision initial eigenvalue guesses
    H = np.zeros((2 * L, 2 * L), dtype=complex)
    sc = complex(s)
    Dc, kc = float(D), float(kap)
    for j in range(L):
        a, b = 2 * j, 2 * j + 1
        H[a, b] = H[b, a] = 1.0
        H[b, b] = Dc - 1j * kc
        if j < L - 1:
            H[a, a + 2] = H[a + 2, a] = -1.0
            H[a + 2, b] = sc
            H[b, a + 2] = np.conj(sc)
    x = np.repeat(np.arange(L), 2)
    g = -0.2 if flux else 0.0
    Hs = H * np.exp(g * (x[None, :] - x[:, None]))
    E0 = np.linalg.eigvals(Hs)

    def dlog(E):
        e = E - D + 1j * kap
        ie = 1 / e
        ul = (-1 + mp.conj(s) * ie) * (-1 + s * ie)
        dul = -(ie ** 2) * (mp.conj(s) * (-1 + s * ie) + s * (-1 + mp.conj(s) * ie))
        d1 = E - ie
        dd1 = 1 + ie ** 2
        d = E - (1 + s2) * ie
        dd = 1 + (1 + s2) * ie ** 2
        r, dr = d1, dd1
        acc = dr / r
        for _ in range(2, L + 1):
            rn = d - ul / r
            drn = dd - dul / r + ul * dr / (r * r)
            r, dr = rn, drn
            acc += dr / r
        return L * ie + acc

    E = [mp.mpc(z.real, z.imag) for z in E0]
    n = len(E)
    for it in range(1, 60):
        mx = 0.0
        Ec = [complex(z) for z in E]
        for i in range(n):
            w = 1 / dlog(E[i])
            sb = mp.mpc(0)
            if it < 8 or mx > 1e-12:
                ei = Ec[i]
                sc_sum = sum(1.0 / (ei - Ec[k]) for k in range(n) if k != i)
                sb = mp.mpc(sc_sum.real, sc_sum.imag)
            dl = w / (1 - w * sb)
            E[i] -= dl
            mx = max(mx, float(abs(dl)))
        if mx < 1e-40:
            break
    else:
        raise RuntimeError(f"Aberth iteration did not converge at L={L} (max step {mx:.2e})")

    tr_err = float(abs(sum(E) - L * (D - 1j * kap)))
    order = sorted(range(n), key=lambda i: -float(E[i].imag))
    occ = [E[i] for i in order[:L]]
    gap_im = float(E[order[L - 1]].imag - E[order[L]].imag)

    # Occupied right eigenvectors by forward recursion
    V = [[mp.mpc(0)] * L for _ in range(2 * L)]
    bc_resid = 0.0
    for col, Ei in enumerate(occ):
        e = Ei - D + 1j * kap
        u = -1 + mp.conj(s) / e
        lo = -1 + s / e
        d1 = Ei - 1 / e
        d = Ei - (1 + s2) / e
        a = [mp.mpc(0)] * (L + 1)
        a[0] = mp.mpf(1)
        a[1] = d1 * a[0] / u
        for j in range(1, L):
            a[j + 1] = (d * a[j] - lo * a[j - 1]) / u
        vec = [mp.mpc(0)] * (2 * L)
        for j in range(L):
            vec[2 * j] = a[j]
            vec[2 * j + 1] = (a[j] + (mp.conj(s) * a[j + 1] if j < L - 1 else 0)) / e
        nr = mp.sqrt(sum(abs(v) ** 2 for v in vec))
        bc_resid = max(bc_resid, float(abs(a[L]) / nr))
        for r in range(2 * L):
            V[r][col] = vec[r] / nr

    # Gram matrix G = V^dag V and Cholesky factorization G = Lch Lch^dag
    G = mp.matrix(L, L)
    for i in range(L):
        for j in range(i, L):
            val = sum(mp.conj(V[r][i]) * V[r][j] for r in range(2 * L))
            if i == j:
                G[i, i] = mp.re(val)
            else:
                G[i, j] = val
                G[j, i] = mp.conj(val)
    Lch = mp.cholesky(G)

    c = (L - ell) // 2
    m_rows = 2 * ell
    Y = mp.matrix(L, m_rows)
    for bi in range(m_rows):
        rhs = [mp.conj(V[2 * c + bi][j]) for j in range(L)]
        sol = [mp.mpc(0)] * L
        for i in range(L):
            s_val = rhs[i] - sum(Lch[i, k] * sol[k] for k in range(i))
            sol[i] = s_val / Lch[i, i]
        for i in range(L):
            Y[i, bi] = sol[i]

    CA = np.zeros((m_rows, m_rows), dtype=complex)
    for i in range(m_rows):
        for j in range(m_rows):
            CA[i, j] = complex(sum(mp.conj(Y[k, i]) * Y[k, j] for k in range(L)))
    CA = 0.5 * (CA + CA.conj().T)
    nu = np.clip(np.linalg.eigvalsh(CA), 0.0, 1.0)
    mask = (nu > 1e-300) & (nu < 1.0)
    S = float(np.sum(-nu[mask] * np.log(nu[mask]) - (1.0 - nu[mask]) * np.log1p(-nu[mask])))
    return dict(L=L, S=S, tr_err=tr_err, bc_resid=bc_resid, gap_im=gap_im, it=it, elapsed=time.time() - t0)


def main():
    parser = argparse.ArgumentParser(description="Arbitrary-precision open-chain central-block entropy.")
    parser.add_argument("--L", default="64,72,88", help="Comma-separated chain lengths (default: 64,72,88)")
    parser.add_argument("--dps", type=int, default=60, help="Decimal digits of precision (default: 60)")
    args = parser.parse_args()
    for L in (int(x) for x in args.L.split(",")):
        res = obc_central_entropy(L, dps=args.dps)
        print(
            f"L={res['L']:3d}  S(2)={res['S']:.12f}  | "
            f"trace_err={res['tr_err']:.1e}  bc_resid={res['bc_resid']:.1e}  "
            f"gap_ImE={res['gap_im']:.2e}  it={res['it']}  ({res['elapsed']:.1f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
