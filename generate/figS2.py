"""Generate the data for Fig. S2: decay rates and jump sizes for the three merging paths.

Writes data/figS2/panel_a_gapped.csv and data/figS2/panel_d.csv, and refreshes the
shared spectrum tables in data/figS2/spectra/.
"""
import math
import os
import sys

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
import figstyle as fs  # noqa: E402

SPECTRA_DIR = os.path.join(HERE, '..', 'data', 'figS2', 'spectra')
import spectra  # noqa: E402

spectra.DATA = SPECTRA_DIR
spectra.compute()
DATA = os.path.join(HERE, '..', 'data', 'figS2')
PI = math.pi

J, OM, ETA = 1.0, 1.0, 0.5
R0 = 0.5
KS_ABC = 0.4
Q_GAP = 0.6
K_ABC = 0.8
NKG = 1601
KS_MIN, KS_MAX, NKS = 1e-3, 0.4, 241
PATHS = ('annihilation', 'sqrt_ep', 'linear_ep')
THETA = {'annihilation': PI / 2, 'sqrt_ep': PI / 2, 'linear_ep': 0.0}


def t2(k, th):
    """|t_k|^2 = Omega^2 (1 + eta^2 + 2 eta cos(k - theta))."""
    return OM ** 2 * (1 + ETA ** 2 + 2 * ETA * np.cos(k - th))


T0SQ = OM ** 2 * (1 + ETA ** 2)
A1 = 2 * ETA * OM ** 2 * math.sin(PI / 2)


def params(path, ks):
    """(Delta, kappa, theta) on a path at the IDP momentum k_*."""
    th = THETA[path]
    Dl = -2 * J * math.cos(ks)
    if path == 'annihilation':
        kap = 2 * R0 * math.sqrt(t2(0.0, th))
    elif path == 'sqrt_ep':
        kap = 2 * math.sqrt(t2(0.0, th) - 2 * A1 * math.sin(ks))
    else:
        kap = 2 * math.sqrt(t2(ks, th) - 2 * OM ** 2 * math.sin(ks))
    return Dl, kap, th


def bloch(k, Dl, kap, th):
    """Full Bloch Hamiltonian H_k (2x2)."""
    t = OM * (1 + ETA * np.exp(1j * (th - k)))
    return np.array([[-2 * J * math.cos(k), t], [np.conj(t), Dl - 1j * kap]], complex)


def lam(k, Dl, kap, th):
    """lambda_k with Im lambda_k >= 0 (vectorized in k)."""
    d = 0.5 * (-2 * J * np.cos(k) - Dl + 1j * kap)
    l2 = d * d + t2(k, th)
    lm = np.sqrt(l2 + 0j)
    return np.where(lm.imag < 0, -lm, lm), l2, d


def closed_T(path, ks):
    """T_pm = 1 - r_pm^2 from the closed forms of the three paths (returns T_+, T_-)."""
    s = np.sin(ks)
    if path == 'annihilation':
        th = THETA[path]
        return (1 - R0 ** 2 * T0SQ / t2(ks, th), 1 - R0 ** 2 * T0SQ / t2(-ks, th))
    if path == 'sqrt_ep':
        return (3 * A1 * s / (T0SQ + A1 * s), A1 * s / (T0SQ - A1 * s))
    T = 2 * OM ** 2 * s / t2(ks, 0.0)
    return (T, T)


def compute():
    os.makedirs(DATA, exist_ok=True)
    ks = np.geomspace(KS_MIN, KS_MAX, NKS)

    # (d) jump size at the two IDPs
    cols, names = [ks], ['kstar']
    for path in PATHS:
        Tp, Tm = closed_T(path, ks)
        cols += [np.sqrt(Tp), np.sqrt(Tm)]
        names += ['sqrtT_plus_' + path, 'sqrtT_minus_' + path]
    fs.write_csv(os.path.join(DATA, 'panel_d.csv'), [
        'Fig. S2(d): jump size T_pm^{1/2} = (1 - r_pm^2)^{1/2} of the occupied Bloch state at the IDPs',
        'at +k_* (plus) and -k_* (minus), against k_*. J = Omega = 1, eta = 1/2,',
        'Delta = -2J cos k_*.',
        'Columns: kstar, sqrtT_plus_<path>, sqrtT_minus_<path> for the three merging paths.',
    ], names, cols, fmt='%.12g')

    # (a) beyond the merging point, Delta = -2J cosh(Q_GAP), same kappa
    _, kap0, th0 = params('annihilation', 0.0)
    Dg = -2 * J * math.cosh(Q_GAP)
    kg = np.linspace(-K_ABC, K_ABC, NKG)
    lm, _, _ = lam(kg, Dg, kap0, th0)
    gp_g, gm_g = 0.5 - lm.imag / kap0, 0.5 + lm.imag / kap0
    fs.write_csv(os.path.join(DATA, 'panel_a_gapped.csv'), [
        'Fig. S2(a), dashed curves: decay rates beyond the merging point of the annihilation path.',
        'Delta = -2J cosh(%g) = %.10g, kappa = sqrt(5)/2, theta = pi/2, J = Omega = 1, eta = 1/2.' % (Q_GAP, Dg),
        'Gamma_pm/kappa = 1/2 -+ Im(lambda_k)/kappa, lambda_k^2 = ((omega_k - Delta + i kappa)/2)^2 + |t_k|^2',
        'with Im lambda_k >= 0 (plus: occupied, more slowly decaying mode).',
        'Columns: k, Gamma_plus_gapped, Gamma_minus_gapped.',
    ], ['k', 'Gamma_plus_gapped', 'Gamma_minus_gapped'], [kg, gp_g, gm_g], fmt='%.12g')
    print('data written in', DATA)


if __name__ == '__main__':
    os.makedirs(DATA, exist_ok=True)
    compute()
