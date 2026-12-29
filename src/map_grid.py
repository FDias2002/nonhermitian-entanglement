"""Generate the crossover-map and boundary data for Fig. 1."""
import os, math
import numpy as np
import idplib as L
import figstyle as fs
DATA = None

XLO, XHI = 0.05, 200.0
NX = 120                      # x values of the map (log spaced)
SUB = 4                       # dense grid: SUB times finer (derivative, 1% lines, cuts)
R_MAIN = np.linspace(0.0, 0.99, 60)
R_TOP = np.array([0.993, 0.996, 0.998, 0.999, 0.9995, 0.9999])   # fills the strip 0.99 < r < 1
TOL = 0.01                    # relative accuracy that defines x_small(r), x_large(r)
R_CUTS = (0.0, 0.5, 0.9)
X_UPS = np.arange(150.0, 300.5, 10.0)                            # window that defines Upsilon(r)


# ----------------------------------------------------------------------
# numerics
# ----------------------------------------------------------------------
def G_from(gam, r):
    return float(2 * np.sum(L.hbin(L.nu_minus(gam, r))))


def small_form(x, r):
    """2 h(nu_-(x/pi)); defined for x <= pi (nan beyond)."""
    x = np.asarray(x, float)
    out = np.full(x.shape, np.nan)
    m = x <= math.pi
    out[m] = 2 * L.hbin(L.nu_minus(x[m] / math.pi, r))
    return out


def large_form(x, B, U):
    return 2 * B * np.log(2 * np.asarray(x, float)) + U


def upsilon_psi(r):
    """Upsilon(r) from the asymptotic density of the sine-kernel eigenvalues (cross-check)."""
    from scipy.integrate import quad
    from scipy.special import digamma

    def f(b):
        g = 1.0 / (1.0 + math.exp(math.pi * b))
        return float(L.hbin(np.array([L.nu_minus(g, r)]))[0])
    return -2 / math.pi * quad(lambda b: digamma(0.5 + 0.5j * b).real * f(b), -30, 30, limit=400)[0]


def first_crossing(lx, dev, tol):
    """Smallest x at which |dev| reaches tol (dev within tol at the left end)."""
    a = np.abs(dev) - tol
    idx = np.nonzero(a >= 0)[0]
    if len(idx) == 0 or idx[0] == 0:
        return float('nan')
    i = idx[0]
    return math.exp(lx[i - 1] + (lx[i] - lx[i - 1]) * (-a[i - 1]) / (a[i] - a[i - 1]))


def last_crossing(lx, dev, tol):
    """Largest x at which |dev| reaches tol (dev within tol at the right end)."""
    a = np.abs(dev) - tol
    idx = np.nonzero(a >= 0)[0]
    if len(idx) == 0 or idx[-1] == len(a) - 1:
        return float('nan')
    i = idx[-1]
    return math.exp(lx[i] + (lx[i + 1] - lx[i]) * (-a[i]) / (a[i + 1] - a[i]))


def compute():
    os.makedirs(DATA, exist_ok=True)
    xd = np.geomspace(XLO, XHI, (NX - 1) * SUB + 1)
    lx = np.log(xd)
    spec = [L.sine_gammas(x) for x in xd]
    spec_u = [L.sine_gammas(x) for x in X_UPS]
    rs = np.concatenate([R_MAIN, R_TOP])
    for rc in R_CUTS:                                   # the cuts must be rows of the grid or extra rows
        if np.min(np.abs(rs - rc)) > 1e-12:
            rs = np.sort(np.append(rs, rc))
    in_map = np.array([np.min(np.abs(np.concatenate([R_MAIN, R_TOP]) - r)) < 1e-12 for r in rs])

    G = np.array([[G_from(g, r) for g in spec] for r in rs])
    B = np.array([L.B1(r) for r in rs])
    U_all = np.array([[G_from(g, r) - 2 * b * math.log(2 * x) for g, x in zip(spec_u, X_UPS)]
                      for r, b in zip(rs, B)])
    U, U_spread = U_all.mean(axis=1), U_all.max(axis=1) - U_all.min(axis=1)
    slope = np.gradient(G, lx, axis=1, edge_order=2) / (2 * B[:, None])

    xs_small, xs_large = [], []
    for i, r in enumerate(rs):
        ds = small_form(xd, r) / G[i] - 1
        ds[np.isnan(ds)] = 1.0
        dl = large_form(xd, B[i], U[i]) / G[i] - 1
        xs_small.append(first_crossing(lx, ds, TOL))
        xs_large.append(last_crossing(lx, dl, TOL))
    xs_small, xs_large = np.array(xs_small), np.array(xs_large)

    # --- map (long format) ---
    sel = np.arange(0, len(xd), SUB)
    rr, xx = np.meshgrid(rs[in_map], xd[sel], indexing='ij')
    fs.write_csv(os.path.join(DATA, 'map.csv'), [
        'Fig. 1: crossover function G_r(x) and its normalized logarithmic slope on the map grid.',
        'G = G_r(x) = 2 sum_m h(nu_-(gamma_m(x))), gamma_m: eigenvalues of the sine kernel on [0,x] (idplib.G_r).',
        'slope_norm = [dG_r/d ln x] / [2 B(r)], B(r) = idplib.B1(r) (Xiao-Ryu coefficient of one IDP);',
        'derivative: second-order finite differences on a log grid %d times finer (%d points) than the one saved here.' % (SUB, len(xd)),
        'grid: %d values of r (60 equally spaced in [0, 0.99] plus %s) x %d values of x log-spaced in [%g, %g]; row-major (r outer).'
        % (int(in_map.sum()), ', '.join('%g' % v for v in R_TOP), len(sel), XLO, XHI),
    ], ['r', 'x', 'G', 'slope_norm'],
        [rr.ravel(), xx.ravel(), G[in_map][:, sel].ravel(), slope[in_map][:, sel].ravel()])

    # --- boundaries ---
    fs.write_csv(os.path.join(DATA, 'boundaries.csv'), [
        'Fig. 1: constants of the large-x form and 1% lines, for each r of the map.',
        'B = idplib.B1(r);  Upsilon = mean over x = 150, 160, ..., 300 of G_r(x) - 2 B ln 2x;',
        'Upsilon_spread = max - min of that quantity over the window;',
        'x_small = smallest x at which |2 h(nu_-(x/pi)) / G_r(x) - 1| = %g;' % TOL,
        'x_large = largest x at which |(2 B ln 2x + Upsilon) / G_r(x) - 1| = %g.' % TOL,
    ], ['r', 'B', 'Upsilon', 'Upsilon_spread', 'x_small', 'x_large'],
        [rs[in_map], B[in_map], U[in_map], U_spread[in_map], xs_small[in_map], xs_large[in_map]])

