"""Entropy crossover on the annihilation path: cached-data extraction, scaling curves, and plotting helpers.

Model (annihilation path of the lossy sawtooth chain):
  J = Omega = 1, eta = 1/2, theta = pi/2, Delta = -2J cos k_*, kappa = 2 r0 |t_0| = sqrt(5) r0, |t_0|^2 = 5/4.
  Two IDPs at +-k_* with overlaps r_+- = r0 [1.25/(1.25 +- sin k_*)]^{1/2} -> r0 at the merging point (k_* = 0).
  The IDP at -k_* exists only for sin k_* < 1.25 T0, T0 = 1 - r0^2 (exact on this path).

Panels (single column, W1 = 3.4 in):
  (a) delta S = S(ell, k_*) - S_m(ell) against x = ell k_* for r0 = 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, at
      ell = 1024 (open circles) and ell = 2048 (dots); lines: G_{r0}(x) (idplib.G_r), no free parameter.
  (b) (delta S - G_{r0}(x))/k_* against x for r0 = 0.5 at ell = 64, 256, 1024, 4096 (open or filled markers) and
      ell = 2048 (dots joined by a thin line): the points of different ell agree within 6% (2.3% for ell >= 256),
      so the residual is linear in k_* at fixed x.

Data sources:
  data/inputs/scanA.json           scan (model 'sawA'): S for all r0 and ell = 64 ... 2048 on the full x
                                   grid, ell = 4096 at a few x (r0 = 0.25, 0.5, 0.9); merged state (x = 0)
                                   for ell <= 2048.
  data/inputs/S_table_A_r050.json  table at r0 = 0.5: S_m(ell = 4096) = S[ell][k_* = 0].
Written by extract() and compute_curves(): data/fig3/points.csv (every point with two IDPs), curves.csv
(G_{r0} on a fine grid), and ratios.csv (rho_2048/rho_4096 at r0 = 0.5).
Plotting helpers are used by plot/fig3.py; markers encode ell and colour encodes r0.
"""
import math
import os

import numpy as np
import figstyle as fs

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
DATA = os.path.join(HERE, '..', 'data', 'fig3')
SCAN = os.path.join(ROOT, 'data', 'inputs', 'scanA.json')
TABLE = os.path.join(ROOT, 'data', 'inputs', 'S_table_A_r050.json')
MODEL = 'sawA'

R0S = (0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
ABS_T0_SQ = 1.25                          # |t_0|^2 = Omega^2 (1 + eta^2 + 2 eta cos theta) = 5/4 (exact)
ELL_A = (1024, 2048)                      # panel (a)
R0_B = 0.5                                # panel (b): this overlap only
ELL_B = (64, 256, 1024, 2048, 4096)       # panel (b)
ELL_LINE = 2048                           # panel (b): these points are joined by a line (full x grid)
X_CURVE = (0.03, 200.0, 500)              # grid of G_{r0}(x): log-spaced (min, max, number)
XLIM = (0.035, 150.0)
YLIM_A = (-0.15, 5.0)


def _close(a, b):
    return abs(a - b) < 1e-9


# ----------------------------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------------------------
def _idplib():
    import idplib
    return idplib


def extract():
    """Read the cached scan and table, compute delta S, G_{r0}(x) and the residual; write data/points.csv and
    data/ratios.csv."""
    L = _idplib()
    d = fs.read_json(SCAN)
    tab = fs.read_json(TABLE)
    recs = {}
    for v in d.values():
        if v.get('model') != MODEL:
            continue
        r0 = round(float(v['r0']), 6)
        if not any(_close(r0, r) for r in R0S):
            continue
        recs[(r0, int(v['ell']), round(float(v['x']), 9))] = v
    # merged state S_m(ell): the x = 0 entries of the scan (ell <= 2048); ell = 4096 at r0 = 0.5 from the table
    Sm = {(r0, l): v['S'] for (r0, l, x), v in recs.items() if x == 0.0}
    ells_t = list(tab['ell'])
    j0 = list(tab['kstar']).index(0)
    assert _close(tab['params']['r0'], 0.5) and _close(tab['params']['eta'], 0.5)
    for l in ells_t:
        s_t = tab['S'][ells_t.index(l)][j0]
        if (0.5, l) in Sm:                # same code: the two files must agree exactly
            assert abs(Sm[(0.5, l)] - s_t) < 1e-13, (l, Sm[(0.5, l)], s_t)
        elif s_t is not None:
            Sm[(0.5, l)] = s_t
    Gc = {}
    rows, skipped = [], []
    for (r0, l, x) in sorted(recs):
        if x == 0.0:
            continue
        v = recs[(r0, l, x)]
        if (r0, l) not in Sm:
            skipped.append((r0, l, x))    # no merged state at this ell (r0 = 0.25, 0.9 at ell = 4096)
            continue
        if not (v['eps2p'] > 0 and v['eps2m'] > 0):
            skipped.append((r0, l, x))    # only one IDP (sin k_* > 1.25 T0)
            continue
        ks = float(v['ks'])
        assert abs(l * ks - x) < 1e-9
        if (r0, x) not in Gc:
            Gc[(r0, x)] = L.G_r(x, r0)
        G = Gc[(r0, x)]
        dS = v['S'] - Sm[(r0, l)]
        rho = dS - G
        fb = math.sin(ks) / (ABS_T0_SQ * (1 - r0 ** 2))
        in_a = int(l in ELL_A)
        in_b = int(_close(r0, R0_B) and l in ELL_B)
        rows.append([r0, l, x, ks, v['S'], Sm[(r0, l)], dS, G, rho, rho / ks, fb, in_a, in_b])
    rows = np.array(rows, float)
    cols = ['r0', 'ell', 'x', 'kstar', 'S', 'S_m', 'dS', 'G', 'rho', 'a', 'frac_bound', 'in_panel_a', 'in_panel_b']
    fs.write_csv(os.path.join(DATA, 'points.csv'), [
        'Fig. 3: von Neumann entropy (natural log) of a block of ell unit cells of the lossy sawtooth',
        'chain on the annihilation path: J = Omega = 1, eta = 1/2, theta = pi/2, Delta = -2J cos k_*, kappa = 2 r0 |t_0|,',
        '|t_0|^2 = 5/4; IDPs at +-k_*, overlap r0 at the merging point (k_* = 0).',
        'Produced by collapse.py extract() from data/inputs/scanA.json (model sawA, key S) and',
        'data/inputs/S_table_A_r050.json (S[ell][kstar = 0] for ell = 4096, r0 = 0.5); the two files agree',
        'at ell <= 2048.  Numerical round-off of S: up to 4e-9 (ell = 2048), 1.6e-8 (ell = 4096).',
        'columns: x = ell kstar;  dS = S - S_m (S_m = S_m(ell), merged state at the same ell);',
        '  G = G_{r0}(x) = 2 sum_m h(nu(gamma_m(x); r0)) from idplib.G_r (sine-kernel Nystrom);',
        '  rho = dS - G;  a = rho / kstar;  frac_bound = sin kstar / [1.25 (1 - r0^2)] (< 1: IDP at -kstar exists);',
        '  in_panel_a: ell in {%s};  in_panel_b: r0 = %g and ell in {%s}.'
        % (', '.join(map(str, ELL_A)), R0_B, ', '.join(map(str, ELL_B))),
        'Only points with two IDPs (eps2p > 0 and eps2m > 0 in the scan); %d points without a merged entry or without'
        % len(skipped),
        '  the second IDP are not listed.',
    ], cols, [rows[:, i] for i in range(rows.shape[1])], fmt='%.12g')
    print('points.csv: %d points (%d skipped)' % (len(rows), len(skipped)))

    # ratio of the residuals at ell = 2048 and 4096 (fixed x), r0 = 0.5
    P = {c: rows[:, i] for i, c in enumerate(cols)}
    out = []
    for x in sorted(set(P['x'][(P['ell'] == 4096) & (np.abs(P['r0'] - R0_B) < 1e-9)])):
        i2 = np.nonzero((P['ell'] == 2048) & (np.abs(P['r0'] - R0_B) < 1e-9) & (np.abs(P['x'] - x) < 1e-9))[0]
        i4 = np.nonzero((P['ell'] == 4096) & (np.abs(P['r0'] - R0_B) < 1e-9) & (np.abs(P['x'] - x) < 1e-9))[0]
        if len(i2) and len(i4):
            r2, r4 = P['rho'][i2[0]], P['rho'][i4[0]]
            out.append([x, r2, r4, r2 / r4, P['a'][i2[0]], P['a'][i4[0]]])
    out = np.array(out)
    fs.write_csv(os.path.join(DATA, 'ratios.csv'), [
        'Fig. 3(b): residuals rho = S - S_m(ell) - G_{r0}(x) at r0 = 0.5, ell = 2048 and 4096, same x (from points.csv);',
        'ratio = rho_2048 / rho_4096 (exactly 2 if rho = a(x) k_*);  a = rho / k_*.  Produced by collapse.py extract().',
    ], ['x', 'rho_2048', 'rho_4096', 'ratio', 'a_2048', 'a_4096'], [out[:, i] for i in range(out.shape[1])],
        fmt='%.10g')
    print('ratios.csv: rho_2048/rho_4096 = ' + ', '.join('%g: %.5f' % (o[0], o[3]) for o in out))


def compute_curves():
    """G_{r0}(x) on a log grid, with idplib.G_r."""
    L = _idplib()
    x = np.geomspace(*X_CURVE)
    cols, names = [x], ['x']
    for r0 in R0S:
        cols.append(np.array([L.G_r(v, r0) for v in x]))
        names.append('G_r0_%g' % r0)
    fs.write_csv(os.path.join(DATA, 'curves.csv'), [
        'Fig. 3(a), lines: crossover function G_{r0}(x) = 2 sum_m h(nu(gamma_m(x); r0)), h(v) = -v ln v - (1-v) ln(1-v),',
        'nu(gamma; r) = [1 - (1 - 4 (1 - r^2) gamma (1 - gamma))^{1/2}]/2, gamma_m(x): eigenvalues of the sine kernel',
        'sin(u-v)/(pi(u-v)) on [0, x] (Gauss-Legendre Nystrom, max(60, 1.5x + 60) nodes): idplib.G_r.',
        '%d log-spaced x in [%g, %g].  Produced by collapse.py compute_curves().' % (X_CURVE[2], X_CURVE[0], X_CURVE[1]),
    ], names, cols)
    print('curves.csv written')


# ----------------------------------------------------------------------------------------------------
# drawing (from data/ only)
# ----------------------------------------------------------------------------------------------------
# markers of the block sizes (same marker for the same ell in both panels)
ELL_MK = {64: dict(marker='v', ms=3.9, open=True), 256: dict(marker='s', ms=3.3, open=True),
          1024: dict(marker='o', ms=3.8, open=True), 2048: dict(marker='o', ms=1.9, open=False),
          4096: dict(marker='D', ms=3.0, open=False)}


def _mk(ax, x, y, colour, ell, zorder=4, **kw):
    s = ELL_MK[ell]
    if s['open']:
        return ax.plot(x, y, ls='none', marker=s['marker'], ms=s['ms'], mfc='none', mec=colour, mew=0.75,
                       zorder=zorder, **kw)[0]
    if ell == 2048:
        return ax.plot(x, y, ls='none', marker=s['marker'], ms=s['ms'], mfc=colour, mec=colour, mew=0.0,
                       zorder=zorder + 1, **kw)[0]
    return ax.plot(x, y, ls='none', marker=s['marker'], ms=s['ms'], mfc=colour, mec=fs.WHITE, mew=0.5,
                   zorder=zorder + 0.5, **kw)[0]


def _handle(colour, ell, line=False):
    from matplotlib.lines import Line2D
    s = ELL_MK[ell]
    kw = dict(color=colour, lw=fs.LW_GUIDE if line else 0.0, ls='-' if line else 'none', marker=s['marker'],
              ms=s['ms'])
    if s['open']:
        kw.update(mfc='none', mec=colour, mew=0.75)
    elif ell == 2048:
        kw.update(mfc=colour, mec=colour, mew=0.0)
    else:
        kw.update(mfc=colour, mec=fs.WHITE, mew=0.5)
    return Line2D([], [], **kw)


def _row_major(items, ncol):
    """Reorder `items` so that a matplotlib legend with `ncol` columns, which matplotlib fills column by
    column, reads in the original order row by row (5 entries, 3 columns: rows 64, 256, 1024 / 2048, 4096)."""
    nrows, nlarge = divmod(len(items), ncol)
    rows_per_col = [nrows + 1] * nlarge + [nrows] * (ncol - nlarge)
    return [items[r * ncol + c] for c, h in enumerate(rows_per_col) for r in range(h)]


def _spread(ys, gap):
    """Positions as close as possible to ys (sorted descending) with neighbours at least `gap` apart."""
    ys = list(ys)
    out = ys[:]
    for _ in range(200):
        moved = False
        for i in range(len(out) - 1):
            d = out[i] - out[i + 1]
            if d < gap:
                s = 0.5 * (gap - d)
                out[i] += s
                out[i + 1] -= s
                moved = True
        if not moved:
            break
    return out


