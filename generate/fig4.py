"""Generate the data for Fig. 4: Bloch-state infidelity, sine-kernel eigenvalues and single-mode entropy.

Writes data/panel_a_infidelity.csv, data/panel_b_sine_eigs.csv and data/panel_c_entropy.csv
into data/fig4/.
"""
import math
import os
import sys

import numpy as np
from scipy.linalg import eigh_tridiagonal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
import figstyle as fs  # noqa: E402

DATA = os.path.join(HERE, '..', 'data', 'fig4')
PI = math.pi

# ------------------------------------------------------------------------------------------------
# parameters (exact constants)
# ------------------------------------------------------------------------------------------------
J, OM, ETA, TH = 1.0, 1.0, 0.5, PI / 2
R0 = 0.5
KSTARS = (0.4, 0.2, 0.1)
XS = (5.0, 20.0, 80.0)
RS = (0.0, 0.5, 0.9)
QMAX = 3.0                      # plotted range of k/k_* in (a)
MMAX = 40                       # eigenvalues stored per x in (b)
GMIN = 1e-3                     # (b): each spectrum is drawn up to its first m with gamma_m < GMIN


def tag(v):
    return ('%g' % v).replace('.', 'p')


# ------------------------------------------------------------------------------------------------
# (a) sawtooth chain on the annihilation path
# ------------------------------------------------------------------------------------------------
def t_k(k):
    return OM * (1 + ETA * np.exp(1j * (TH - k)))


T0ABS = abs(complex(t_k(0.0)))           # |t_0| = (5/4)^{1/2}
KAPPA = 2 * R0 * T0ABS                   # kappa = 2 r0 |t_0| = 5^{1/2}/2


def occupied(k, delta, kappa=KAPPA):
    """Normalized right eigenvector of E_+ = c_k + lambda_k (Im lambda_k >= 0; Re > 0 if Im = 0)."""
    k = np.asarray(k, float)
    d = 0.5 * (-2 * J * np.cos(k) - delta + 1j * kappa)
    t = t_k(k)
    lam = np.sqrt(d * d + np.abs(t) ** 2 + 0j)
    flip = (lam.imag < 0) | ((lam.imag == 0) & (lam.real < 0))
    lam = np.where(flip, -lam, lam)
    u = np.stack([t, lam - d], axis=-1)
    return u / np.linalg.norm(u, axis=-1, keepdims=True)


def infidelity(k, kstar):
    u1 = occupied(k, -2 * J * math.cos(kstar))      # half-separation k_*
    u0 = occupied(k, -2 * J)                         # merged state (k_* = 0), same kappa
    return 1.0 - np.abs(np.sum(np.conj(u1) * u0, axis=-1)) ** 2


def q_grid():
    """k/k_* on [-QMAX, QMAX], three segments that stop 1e-7 short of the jumps at q = -1, +1."""
    d = 1e-7
    segs = [(-QMAX, -1 - d, -1), (-1 + d, 1 - d, 0), (1 + d, QMAX, 1)]
    q, s = [], []
    for a, b, lab in segs:
        n = int(round(400 * (b - a))) + 1
        v = np.linspace(a, b, n)
        q.append(v)
        s.append(np.full(n, lab))
    return np.concatenate(q), np.concatenate(s)


def make_panel_a():
    q, seg = q_grid()
    cols = [q]
    for ks in KSTARS:
        cols.append(infidelity(q * ks, ks))
    cols.append(seg)
    fs.write_csv(os.path.join(DATA, 'panel_a_infidelity.csv'),
                 ['Fig. 4(a): infidelity 1 - |u_k(k_*)^dag u_k(0)|^2 between the occupied Bloch state at',
                  'half-separation k_* and that of the merged state (k_* = 0), lossy sawtooth chain, annihilation',
                  'path. Columns: q = k/k_*; I_ks<k_*> = infidelity at k = q k_*;',
                  'segment = -1 (q < -1), 0 (|q| < 1), +1 (q > 1).'],
                 ['q'] + ['I_ks' + tag(ks) for ks in KSTARS] + ['segment'], cols, fmt='%.15g')


# ------------------------------------------------------------------------------------------------
# (b) sine-kernel eigenvalues by the prolate route
# ------------------------------------------------------------------------------------------------
def _legendre_at0(N):
    """P_k(0) and P_k'(0), k = 0..N-1 (exact recurrences)."""
    p0 = np.zeros(N)
    p0[0] = 1.0
    for k in range(0, N - 2, 2):
        p0[k + 2] = -(k + 1.0) / (k + 2.0) * p0[k]
    dp0 = np.zeros(N)
    for k in range(1, N, 2):
        dp0[k] = k * p0[k - 1]                     # P_k'(0) = k P_{k-1}(0)
    return p0, dp0


def sine_eigs(x, nkeep=None, extra=60, nleg=None):
    """gamma_m(x), m = 1..nkeep, of the kernel sin(u-u')/[pi(u-u')] on [0, x], decreasing."""
    c = 0.5 * float(x)
    if nkeep is None:
        nkeep = int(2 * c / PI) + extra
    N = nleg if nleg is not None else 2 * nkeep + int(1.5 * c) + 120
    N += N % 2
    k = np.arange(N, dtype=float)
    # <Pbar_k|s^2|Pbar_k> = (2k(k+1)-1)/((2k-1)(2k+3)),  <Pbar_k|s^2|Pbar_{k+2}> = (k+1)(k+2)/((2k+3)((2k+1)(2k+5))^{1/2})
    diag = k * (k + 1) + c * c * (2 * k * (k + 1) - 1) / ((2 * k - 1) * (2 * k + 3))
    off = c * c * (k + 1) * (k + 2) / ((2 * k + 3) * np.sqrt((2 * k + 1) * (2 * k + 5)))
    p0, dp0 = _legendre_at0(N)
    nrm = np.sqrt(k + 0.5)
    gam = []
    for par in (0, 1):
        dg = diag[par::2]
        of = off[par::2][:len(dg) - 1]
        _, V = eigh_tridiagonal(dg, of)            # ascending prolate eigenvalues chi_n
        if par == 0:
            mu = math.sqrt(2.0) * V[0, :] / ((nrm[0::2] * p0[0::2]) @ V)
        else:
            mu = (2 * c / 3.0) * math.sqrt(1.5) * V[0, :] / ((nrm[1::2] * dp0[1::2]) @ V)
        gam.append((c / (2 * PI)) * mu ** 2)
    ne, no = (nkeep + 1) // 2, nkeep // 2
    g = np.empty(ne + no)
    g[0::2] = gam[0][:ne]                          # n = 0, 2, 4, ... (even prolate functions)
    g[1::2] = gam[1][:no]                          # n = 1, 3, 5, ... (odd)
    return np.clip(g, 0.0, 1.0)


def make_panel_b():
    m = np.arange(1, MMAX + 1)
    cols, lines = [m], []
    for x in XS:
        g = sine_eigs(x)
        cols.append(g[:MMAX])
        lines.append('x = %g: sum of all %d computed gamma_m - x/pi = %.1e; largest gamma_m with m > %d: %.1e'
                     % (x, len(g), g.sum() - x / PI, MMAX, g[MMAX:].max()))
    fs.write_csv(os.path.join(DATA, 'panel_b_sine_eigs.csv'),
                 ['Fig. 4(b): eigenvalues gamma_m(x), m = 1..%d (decreasing), of the sine kernel' % MMAX,
                  'sin(u-u\')/[pi(u-u\')] on an interval of length x, with sum_m gamma_m(x) = x/pi.',
                  'Values below about 1e-15 are not accurate.'] + lines,
                 ['m'] + ['gamma_x%d' % x for x in XS], cols, fmt='%.15g')


# ------------------------------------------------------------------------------------------------
# (c) entropy carried by one eigenmode
# ------------------------------------------------------------------------------------------------
def nu_of_gamma(g, r):
    """nu(gamma; r) <= 1/2, root of nu(1-nu) = (1-r^2) gamma (1-gamma), in a cancellation-free form."""
    qv = np.clip((1 - r * r) * g * (1 - g), 0.0, 0.25)
    return 2 * qv / (1 + np.sqrt(1 - 4 * qv))


def hbin(p):
    p = np.asarray(p, float)
    out = np.zeros_like(p)
    m = (p > 0) & (p < 1)
    out[m] = -p[m] * np.log(p[m]) - (1 - p[m]) * np.log1p(-p[m])
    return out


def make_panel_c():
    g = np.linspace(0.0, 1.0, 1001)
    cols = [g] + [hbin(nu_of_gamma(g, r)) for r in RS]
    fs.write_csv(os.path.join(DATA, 'panel_c_entropy.csv'),
                 ['Fig. 4(c): h(nu(gamma; r)) with h(p) = -p ln p - (1-p) ln(1-p) and nu(gamma; r) <= 1/2',
                  'the root of nu(1 - nu) = (1 - r^2) gamma (1 - gamma).'],
                 ['gamma'] + ['h_r' + tag(r) for r in RS], cols, fmt='%.15g')


def ensure_data(force=False):
    os.makedirs(DATA, exist_ok=True)
    jobs = (('panel_a_infidelity.csv', make_panel_a), ('panel_b_sine_eigs.csv', make_panel_b),
            ('panel_c_entropy.csv', make_panel_c))
    for name, fn in jobs:
        if force or not os.path.exists(os.path.join(DATA, name)):
            fn()


if __name__ == '__main__':
    os.makedirs(DATA, exist_ok=True)
    ensure_data(force=True)
