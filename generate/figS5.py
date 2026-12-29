"""Generate the data for Fig. S5: logarithmic coefficient across the merging point.

Writes finite_size.csv, limit.csv, ep_law.csv and meta.json into data/figS5/.
"""
import math
import os
import sys

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
import figstyle as fs  # noqa: E402

DATA = os.path.join(HERE, '..', 'data', 'figS5')
INPUT_DIR = os.path.join(ROOT, 'data', 'inputs')
SRC_DIR = os.path.join(ROOT, 'src')
TABLES = {'annihilation': 'S_table_A_r050.json', 'sqrt_ep': 'S_table_B.json', 'linear_ep': 'S_table_C.json'}
KEYS = ('annihilation', 'sqrt_ep', 'linear_ep')
PATH_CODE = {'annihilation': 0, 'sqrt_ep': 1, 'linear_ep': 2}
TAG = {'annihilation': 'ann', 'sqrt_ep': 'sqrt', 'linear_ep': 'lin'}
R0 = 0.5
LN2 = math.log(2.0)
PI = math.pi


def two_term(T):
    """Two-term law for one IDP: zeta ~ (T/pi^2)[ln(1/T) + 3]."""
    T = np.asarray(T, float)
    return T / PI ** 2 * (np.log(1.0 / T) + 3.0)


def leading(T):
    """Leading term for one IDP: (T/pi^2) ln(1/T)."""
    T = np.asarray(T, float)
    return T / PI ** 2 * np.log(1.0 / T)


def compute():
    sys.path.insert(0, SRC_DIR)
    import idplib as L

    path_fn = {'annihilation': (lambda k: L.path_A(k, R0)), 'sqrt_ep': L.path_B, 'linear_ep': L.path_C}

    def overlaps(key, k):
        _, p = path_fn[key](float(k))
        return L.saw_overlaps(float(k), p)

    def zsum(key, k):
        rp, rm = overlaps(key, k)
        return L.B1(rp) + L.B1(rm)

    os.makedirs(DATA, exist_ok=True)
    J = {key: fs.read_json(os.path.join(INPUT_DIR, f)) for key, f in TABLES.items()}
    meta = dict(description='Fig. S5: logarithmic coefficient and near-EP law.',
                r0=R0, two_zeta_r0=2 * L.B1(R0), zeta_0=L.B1(0.0))

    # finite-size estimates b_ell = [S(2 ell) - S(ell)] / ln 2
    rows = []
    for key in KEYS:
        d = J[key]
        ells = list(d['ell'])
        ks = list(d['kstar'])
        if key == 'annihilation':
            S = np.array(d['S'], float).T
            Sg = np.array(d['S_gapped'], float).T
            lim = [0.0 if k == 0 else L.B1(a) + L.B1(b) for k, a, b in zip(ks, d['r_plus'], d['r_minus'])]
        else:
            S = np.array(d['S'], float)
            lim = list(d['B'])
        assert np.all(np.isfinite(S))
        for j in range(len(ells) - 1):
            l, l2 = ells[j], ells[j + 1]
            assert l2 == 2 * l
            for n, k in enumerate(ks):
                rows.append([PATH_CODE[key], l, l2, k, 0 if k == 0 else 1, l * k,
                             (S[n, j + 1] - S[n, j]) / LN2, lim[n]])
            if key == 'annihilation':
                for n, q in enumerate(d['q']):
                    rows.append([PATH_CODE[key], l, l2, -q, -1, 0.0, (Sg[n, j + 1] - Sg[n, j]) / LN2, 0.0])
    rows = np.array(rows, float)
    fs.write_csv(os.path.join(DATA, 'finite_size.csv'), [
        'Fig. S5(a), markers: b_ell = [S(2 ell) - S(ell)] / ln 2 for the three merging paths.',
        'path: 0 = annihilation, 1 = square-root EP, 2 = linear EP. abscissa: k_* (side = +1),',
        '0 (side = 0), -q (side = -1, annihilation path only). x = ell k_*.',
        'limit: ell -> infinity coefficient at that point, zeta(r_+) + zeta(r_-).',
    ], ['path', 'ell', 'ell2', 'abscissa', 'side', 'x', 'b_ell', 'limit'], [rows[:, i] for i in range(8)])

    # ell -> infinity coefficient on a fine grid
    kf = np.unique(np.concatenate([np.linspace(0.0, 0.52, 1041)[1:], np.geomspace(1e-7, 1e-2, 120)]))
    cols, names = [kf], ['kstar']
    for key in KEYS:
        rr = np.array([overlaps(key, k) for k in kf])
        z = np.array([L.B1(a) + L.B1(b) for a, b in rr])
        cols += [rr[:, 0], rr[:, 1], z]
        names += ['r_plus_' + TAG[key], 'r_minus_' + TAG[key], 'zeta_sum_' + TAG[key]]
    fs.write_csv(os.path.join(DATA, 'limit.csv'), [
        'Fig. S5(a), thick lines: ell -> infinity coefficient of ln(ell), zeta(r_+) + zeta(r_-).',
        'Columns: kstar, r_plus_<path>, r_minus_<path>, zeta_sum_<path> for the three merging paths.',
    ], names, cols, fmt='%.12g')

    # exact sum, two-term law and leading term on the EP paths
    def ep_block(kk):
        out = [kk]
        for key in ('sqrt_ep', 'linear_ep'):
            rr = np.array([overlaps(key, k) for k in kk])
            Tp, Tm = 1 - rr[:, 0] ** 2, 1 - rr[:, 1] ** 2
            ex = np.array([L.B1(a) + L.B1(b) for a, b in rr])
            out += [Tp, Tm, ex, two_term(Tp) + two_term(Tm), leading(Tp) + leading(Tm)]
        return out

    names = ['kstar'] + [p + '_' + t for t in ('sqrt', 'lin')
                         for p in ('T_plus', 'T_minus', 'exact', 'two_term', 'leading')]
    hdr = ['Fig. S5(b): EP paths (sqrt = square-root EP, lin = linear EP).',
           'T_pm = 1 - r_pm^2; exact = zeta(r_+) + zeta(r_-);',
           'two_term = sum_pm (T_pm/pi^2)[ln(1/T_pm) + 3]; leading = sum_pm (T_pm/pi^2) ln(1/T_pm).']
    kl = np.geomspace(1e-3, 0.55, 400)
    fs.write_csv(os.path.join(DATA, 'ep_law.csv'), hdr, names, ep_block(kl), fmt='%.12g')
    fs.write_json(os.path.join(DATA, 'meta.json'), meta)
    print('data written in', DATA)


if __name__ == '__main__':
    os.makedirs(DATA, exist_ok=True)
    compute()
