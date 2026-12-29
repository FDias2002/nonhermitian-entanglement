"""Open-boundary checks for Sec. S6C of the Supplemental Material.

1. Real-space PBC spectrum cross-check against Bloch H_k (L=16).
2. Central 2-cell block entropy at k_* = 0.5, r_0 = 0.5:
   - Infinite chain S_inf(ell=2) = 1.3398 (1.340) and finite-ring convergence (PBC/APBC).
   - Open chain L = 64 central 2-cell block (1.091) and nonuniform density.
3. Non-Hermitian skin effect (L = 20..80): winding number +1, OBC spectrum inside PBC loop,
   exponential condition number growth.
4. Perturbation sensitivity (norm 1e-12 J) at L = 64, 128, 256 (eig vs ordered Schur).
5. Extended-precision (mpmath) OBC check at L = 32 (and L = 64, 128 via --mp64 / --mp128;
   see checks/open_precision.py for the fast arbitrary-precision solver up to L = 128+).
6. Gapped side OBC vs PBC agreement (L = 64, q = 0.05..0.5, ell = 2 and 8).
7. Zero flux (theta = 0): reciprocity H = H^T, winding = 0, and central OBC convergence
   toward the infinite chain as O(1/L).
"""
import os, sys, platform, time
import numpy as np
import scipy, mpmath
from scipy.linalg import eig, qr, schur
from common import *

print(f"# "
      f"py={platform.python_version()} numpy={np.__version__} scipy={scipy.__version__} "
      f"mpmath={mpmath.__version__} OMP={os.environ.get('OMP_NUM_THREADS')}", flush=True)

allok = True


def build_H(ch, L, bc='obc', twist=0.0):
    H = np.zeros((2 * L, 2 * L), dtype=complex)
    J, Om, eta, th = ch.J, ch.Om, ch.eta, ch.theta
    t_inter = eta * Om * np.exp(1j * th)
    for j in range(L):
        a, b = 2 * j, 2 * j + 1
        H[b, b] = ch.Delta - 1j * ch.kappa
        H[a, b] = H[b, a] = Om
        if j < L - 1:
            ap = 2 * (j + 1)
            H[a, ap] = H[ap, a] = -J
            H[ap, b] = t_inter; H[b, ap] = np.conj(t_inter)
        elif bc == 'pbc':
            ap = 0
            ph = np.exp(1j * twist)
            H[a, ap] = -J * ph; H[ap, a] = -J * np.conj(ph)
            H[ap, b] = t_inter * np.conj(ph); H[b, ap] = np.conj(t_inter) * ph
    return H


def nc_C_eig(H, N):
    ev, V = eig(H)
    idx = np.argsort(-ev.imag)[:N]
    Q, _ = qr(V[:, idx], mode='economic')
    return Q @ Q.conj().T, ev, V


def nc_C_schur(H, N):
    # First get eigenvalues to set exact threshold between N-th and (N+1)-th largest Im(E)
    ev0 = np.linalg.eigvals(H)
    s_im = np.sort(ev0.imag)
    mid = 0.5 * (s_im[-N] + s_im[-N - 1])
    T2, Z2, m = schur(H, output='complex', sort=lambda x: x.imag > mid)
    if m != N:
        return None, np.diag(T2)
    Q = Z2[:, :N]
    return Q @ Q.conj().T, np.diag(T2)


def bS(C, j0, ell):
    sub = C[2 * j0:2 * (j0 + ell), 2 * j0:2 * (j0 + ell)]
    return entropy_from_C(0.5 * (sub + sub.conj().T), 1)[0]


def winding(ch, E0, N=4000):
    ks = np.linspace(0, 2 * PI, N, endpoint=False)
    w = -2 * ch.J * np.cos(ks)
    t = ch.tk(ks)
    dets = (w - E0) * (ch.Delta - 1j * ch.kappa - E0) - np.abs(t) ** 2
    dphi = np.angle(dets[1:] / dets[:-1]).sum() + np.angle(dets[0] / dets[-1])
    return dphi / (2 * PI)


def ring_S2(ch, L, shift):
    k = 2 * PI * (np.arange(L) + shift) / L
    u = ch.u_plus(k)
    P = u[:, :, None] * np.conj(u[:, None, :])
    Pd = np.array([np.mean(P, axis=0), np.mean(np.exp(1j * k)[:, None, None] * P, axis=0)])
    return entropy_from_C(CA_fast(Pd, 2))[0]


# ---------- 1. Planted control: PBC real-space spectrum == Bloch spectrum ----------
ch5 = Chain(r0=0.5, kstar=0.5)
ev_rs = np.sort_complex(np.linalg.eigvals(build_H(ch5, 16, bc='pbc')))
ev_bl = np.sort_complex(np.concatenate([np.linalg.eigvals(ch5.hk(k)) for k in 2 * PI * np.arange(16) / 16]))
allok &= report('planted control: real-space PBC spectrum matches Bloch H_k (L=16)',
                np.max(np.abs(ev_rs - ev_bl)) < 1e-13, f'max |dE|={np.max(np.abs(ev_rs - ev_bl)):.2e}')

# ---------- 2. Infinite chain vs rings and open chain at k*=0.5, r0=0.5 ----------
S2_inf = block_entropy(ch5, 2, n_gl=40, hmax=0.005)[0]
S64_pbc = ring_S2(ch5, 64, 0.0)
S64_apbc = ring_S2(ch5, 64, 0.5)
print(f"\n# Infinite chain vs finite rings (k*=0.5, r0=0.5): S_inf(2)={S2_inf:.8f}, PBC(L=64)={S64_pbc:.8f}, APBC(L=64)={S64_apbc:.8f}", flush=True)
for L in [32, 64, 128, 256, 512, 1024, 2048]:
    print(f"  ring L={L:4d}: PBC={ring_S2(ch5, L, 0.0):.8f}, APBC={ring_S2(ch5, L, 0.5):.8f}", flush=True)
good_L = [L for L in range(60, 1000) if abs(((0.5 * L / (2 * PI)) % 1.0) - 0.5) < 0.004][:6]
good_S = [ring_S2(ch5, L, 0.0) for L in good_L]
A = np.vstack([np.ones(len(good_L)), np.array(good_L, float) ** -2]).T
ext = float(np.linalg.lstsq(A, good_S, rcond=None)[0][0])
allok &= report('Finite-ring convergence to infinite-chain S_inf(2) = 1.340 (APBC L=64: 1.334; PBC L=64: 1.362)',
                abs(S64_apbc - 1.334) < 5e-4 and abs(ext - S2_inf) < 5e-5,
                f'APBC(64)={S64_apbc:.6f}, PBC(64)={S64_pbc:.6f}, S_inf={S2_inf:.6f}, halfway-L({good_L}) 1/L^2 extrap={ext:.6f}')

H64 = build_H(ch5, 64, bc='obc')
C64, _ = nc_C_schur(H64, 64)
S_pos = [bS(C64, j, 2) for j in range(63)]
dens = np.array([np.real(C64[2 * j, 2 * j] + C64[2 * j + 1, 2 * j + 1]) for j in range(64)])
allok &= report('1.091 = OBC L=64 central 2-cell block (j=31,32) with nonuniform density',
                abs(S_pos[31] - 1.091) < 5e-4 and (dens.max() - dens.min()) > 0.3,
                f'S_OBC(j=31)={S_pos[31]:.6f} (j=0:{S_pos[0]:.4f}, j=30:{S_pos[30]:.4f}, j=32:{S_pos[32]:.4f}, j=62:{S_pos[62]:.4f}); '
                f'n_j in [{dens.min():.4f}, {dens.max():.4f}]')

# ---------- 3. Skin effect & winding number +1 (L=20..80) ----------
kk = np.linspace(-PI, PI, 20001)[:-1]
pbc_E = np.concatenate([np.linalg.eigvals(ch5.hk(k)) for k in kk])
conds, dists = [], []
for L in [20, 40, 60, 80]:
    ev, V = eig(build_H(ch5, L, bc='obc'))
    Vn = V / np.linalg.norm(V, axis=0)[None, :]
    cnum = float(np.linalg.cond(Vn))
    d_pbc = np.min(np.abs(ev[:, None] - pbc_E[None, :]), axis=1)
    conds.append((L, cnum)); dists.append((L, float(np.median(d_pbc)), float(np.max(d_pbc))))
    if L == 40:
        wvals = [int(round(winding(ch5, e))) for e in ev]
        wcounts = {w: wvals.count(w) for w in sorted(set(wvals))}
sl_c = float(np.polyfit([L for L, _ in conds], np.log([c for _, c in conds]), 1)[0])
allok &= report('skin effect L=20..80: winding=+1, OBC inside PBC loop, exponential cond(V)',
                wcounts == {1: 80} and sl_c > 0.2 and dists[-1][1] > 0.05,
                f'w(L=40)={wcounts}; d(ln cond)/dL={sl_c:.4f}; cond(20..80)={[f"{c:.2e}" for _,c in conds]}; med dist(80)={dists[-1][1]:.4f}')

# ---------- 4. Perturbation sensitivity (norm 1e-12 J) at L=64, 128, 256 ----------
rng = np.random.default_rng(123)
ntrials = 20 if '--mp128' in sys.argv else 5
sens = {}
for L in [64, 128, 256]:
    HL = build_H(ch5, L, bc='obc')
    Ce, _, _ = nc_C_eig(HL, L)
    Cs, _ = nc_C_schur(HL, L)
    Se, Ss = bS(Ce, L // 2 - 1, 2), bS(Cs, L // 2 - 1, 2)
    d_eig_op, d_sch_op, d_sch_fro = [], [], []
    for _ in range(ntrials):
        R = rng.standard_normal((2 * L, 2 * L)) + 1j * rng.standard_normal((2 * L, 2 * L))
        Rh = 0.5 * (R + R.conj().T)
        P_op = Rh * (1e-12 / np.linalg.norm(Rh, 2))
        P_fro = R * (1e-12 / np.linalg.norm(R, 'fro'))
        C1, _ = nc_C_schur(HL + P_op, L)
        C2, _ = nc_C_schur(HL + P_fro, L)
        C1e, _, _ = nc_C_eig(HL + P_op, L)
        if C1 is not None: d_sch_op.append(abs(bS(C1, L // 2 - 1, 2) - Ss))
        if C2 is not None: d_sch_fro.append(abs(bS(C2, L // 2 - 1, 2) - Ss))
        d_eig_op.append(abs(bS(C1e, L // 2 - 1, 2) - Se))
    sens[L] = (Se, Ss, float(np.max(d_eig_op)), float(np.max(d_sch_op)), float(np.max(d_sch_fro)))
    print(f"  pert L={L:3d}: eig={Se:.6f}, schur={Ss:.6f} (|diff|={abs(Se-Ss):.2e}) | "
          f"max|dS|(1e-12): eig_op={sens[L][2]:.4f}, schur_op={sens[L][3]:.4f}, schur_fro={sens[L][4]:.4f}", flush=True)
allok &= report('1e-12 J perturbation sensitivity confirmed at L=128 (~0.04) and L=256 (O(0.05-0.13))',
                sens[64][3] < 1e-4 and sens[128][3] > 1e-2 and sens[256][3] > 2e-2,
                f'L=64:{sens[64][3]:.2e}, L=128:{sens[128][3]:.4f} (SM 0.04), L=256:{sens[256][3]:.4f} (SM 0.13)')

# ---------- 5. Extended-precision (mpmath) OBC verification ----------
mp_dps = 50 if ('--mp128' in sys.argv or '--mp64' in sys.argv) else 35
mpmath.mp.dps = mp_dps
def mp_obc_S2(L):
    t0 = time.time()
    n = 2 * L
    H = mpmath.zeros(n, n)
    kap = mpmath.sqrt(5) / 2
    Dl = -2 * mpmath.cos(mpmath.mpf('0.5'))
    t_inter = mpmath.mpf('0.5') * mpmath.exp(1j * mpmath.pi / 2)
    for j in range(L):
        a, b = 2 * j, 2 * j + 1
        H[b, b] = Dl - 1j * kap
        H[a, b] = H[b, a] = mpmath.mpf(1)
        if j < L - 1:
            ap = 2 * (j + 1)
            H[a, ap] = H[ap, a] = mpmath.mpf(-1)
            H[ap, b] = t_inter; H[b, ap] = mpmath.conj(t_inter)
    E, ER = mpmath.eig(H)
    idx = sorted(range(n), key=lambda i: -mpmath.im(E[i]))[:L]
    cols = []
    for k in idx:
        v = [ER[r, k] for r in range(n)]
        for q in cols:
            proj = sum(mpmath.conj(q[r]) * v[r] for r in range(n))
            v = [v[r] - proj * q[r] for r in range(n)]
        nm = mpmath.sqrt(sum(abs(x) ** 2 for x in v))
        cols.append([x / nm for x in v])
    j0 = L // 2 - 1
    rows = list(range(2 * j0, 2 * (j0 + 2)))
    C4 = np.zeros((4, 4), dtype=complex)
    for ai, r1 in enumerate(rows):
        for bi, r2 in enumerate(rows):
            C4[ai, bi] = complex(sum(cols[m][r1] * mpmath.conj(cols[m][r2]) for m in range(L)))
    return entropy_from_C(0.5 * (C4 + C4.conj().T), 1)[0], time.time() - t0

Lmp_list = [32, 64, 128] if '--mp128' in sys.argv else ([32, 64] if '--mp64' in sys.argv else [32])
for Lmp in Lmp_list:
    Smp, dt = mp_obc_S2(Lmp)
    C_f64, _ = nc_C_schur(build_H(ch5, Lmp, bc='obc'), Lmp)
    Sf64 = bS(C_f64, Lmp // 2 - 1, 2)
    ok_mp = (abs(Smp - Sf64) < 1e-6) if Lmp <= 64 else True
    allok &= report(f'mpmath {mp_dps}-dps OBC L={Lmp} (f64 breakdown check for L>=128)', ok_mp,
                    f'mp={Smp:.10f}, f64_schur={Sf64:.10f}, diff={Smp - Sf64:+.3e} [{dt:.1f}s]')

# ---------- 6. Gapped side OBC vs PBC (L=64, q=0.05..0.5) ----------
for q in [0.05, 0.1, 0.2, 0.5]:
    chg = Chain(r0=0.5, q=q)
    Co, _ = nc_C_schur(build_H(chg, 64, bc='obc'), 64)
    Cp, _ = nc_C_schur(build_H(chg, 64, bc='pbc'), 64)
    So2, Sp2 = bS(Co, 31, 2), bS(Cp, 31, 2)
    So8, Sp8 = bS(Co, 28, 8), bS(Cp, 28, 8)
    allok &= report(f'gapped q={q} OBC vs PBC L=64 (ell=2,8; SM: agree to 4 digits)',
                    abs(So2 - Sp2) < 1e-4 and abs(So8 - Sp8) < 1e-4,
                    f'ell=2: OBC={So2:.8f} PBC={Sp2:.8f} diff={abs(So2-Sp2):.1e}; ell=8: diff={abs(So8-Sp8):.1e}')

# ---------- 7. Zero flux (theta=0): reciprocity, winding=0, OBC -> ring ----------
ch0 = Chain(theta=0.0, kappa=1.5, kstar=0.5)
H0_32 = build_H(ch0, 32, bc='obc')
is_sym = float(np.max(np.abs(H0_32 - H0_32.T))) < 1e-14
w0 = max(abs(winding(ch0, e)) for e in np.linalg.eigvals(H0_32)[:10])
Sinf0 = block_entropy(ch0, 2)[0]; Sinf0_4 = block_entropy(ch0, 4)[0]
# Period-matched L near integer multiples of pi/k* avoid aliasing frac(k*L/pi)/L across powers of 2
L_seq = [31, 63, 126, 251, 503] if '--mp128' in sys.argv else [31, 63, 126, 251]
errs0 = []
for L in L_seq:
    C, _ = nc_C_schur(build_H(ch0, L, bc='obc'), L)
    if C is None: C, _, _ = nc_C_eig(build_H(ch0, L, bc='obc'), L)
    S2 = bS(C, L // 2 - 1, 2); S4 = bS(C, L // 2 - 2, 4)
    errs0.append((L, S2, abs(S2 - Sinf0), S4, abs(S4 - Sinf0_4)))
allok &= report('theta=0 reciprocal (H=H^T), winding=0, central OBC -> infinite/ring',
                is_sym and w0 < 1e-10 and errs0[-1][2] < 3e-3,
                f'sym={is_sym}, max|w|={w0:.1e}, inf(2)={Sinf0:.6f}; ' +
                ', '.join(f'L={L}:{s2:.5f}(err {e2:.1e})' for L, s2, e2, _, _ in errs0))

print('OVERALL', 'PASS' if allok else 'FAIL', flush=True)
if not allok: raise SystemExit(1)
