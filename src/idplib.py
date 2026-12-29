"""Two-band Bloch, correlation-matrix, and continuum tools for the lossy sawtooth chain.

The traceless Bloch block H_k has eigenvalues +-lambda_k; the occupied root has
Im lambda_k > 0. The symbol P(k) projects onto its normalized right eigenvector, and
the correlation matrix C_A of l cells is block Toeplitz with blocks
P_n = int dk/2pi e^{ikn} P(k).

Model: the lossy sawtooth chain.  Chain sites a_j (hopping J), apex sites b_j
(energy Delta, on-site loss kappa), each b_j coupled to a_j (Omega) and to
a_{j+1} (eta Omega e^{i theta}); theta is the flux through each triangle.
In the basis (a_k, b_k), with a_j = L^{-1/2} sum_k e^{ikj} a_k,
    H_k = [[eps_k, t_k], [t_k^*, Delta - i kappa]],
    eps_k = -2J cos k,   t_k = Omega (1 + eta e^{i(theta - k)}).
eta = 0 is the chain with lossy side sites.

Needs numpy (and scipy only for W(x)).
"""
import math

import numpy as np

PI = math.pi


# ----------------------------------------------------------------------
# model
# ----------------------------------------------------------------------
def saw_block(k, J=1.0, Om=1.0, eta=0.5, th=PI / 2, Dl=-2.0, kap=1.0):
    """Traceless Bloch block of the lossy sawtooth chain (k may be complex:
    the (b,a) entry is written as the analytic continuation of t_k^*)."""
    k = np.asarray(k, dtype=complex)
    eps = -2 * J * np.cos(k)
    d = 0.5 * (eps - Dl + 1j * kap)
    t = Om * (1 + eta * np.exp(1j * (th - k)))
    tc = Om * (1 + eta * np.exp(-1j * (th - k)))
    H = np.empty(k.shape + (2, 2), complex)
    H[..., 0, 0] = d
    H[..., 1, 1] = -d
    H[..., 0, 1] = t
    H[..., 1, 0] = tc
    return H


def saw_full_block(k, J=1.0, Om=1.0, eta=0.5, th=PI / 2, Dl=-2.0, kap=1.0):
    """Block with its trace (for checks of the trace removal)."""
    k = np.asarray(k, dtype=float)
    H = np.empty(k.shape + (2, 2), complex)
    H[..., 0, 0] = -2 * J * np.cos(k)
    H[..., 1, 1] = Dl - 1j * kap
    H[..., 0, 1] = Om * (1 + eta * np.exp(1j * (th - k)))
    H[..., 1, 0] = Om * (1 + eta * np.exp(-1j * (th - k)))
    return H


def ladder_block(k, ks, c0=1.0, g=1.0, w0=0.0):
    """Bloch block of the exceptional-point ladder model (for comparison)."""
    k = np.asarray(k, dtype=complex)
    h = w0 + 1j * (np.cos(k) - math.cos(ks))
    b = g * (2 * math.sin(ks) + np.sin(k) + 1j * (np.cos(k) - math.cos(ks)))
    H = np.empty(k.shape + (2, 2), complex)
    H[..., 0, 0] = h
    H[..., 1, 1] = -h
    H[..., 0, 1] = c0
    H[..., 1, 0] = b
    return H


def t2(k, Om=1.0, eta=0.5, th=PI / 2):
    """|t_k|^2 = Omega^2 (1 + eta^2 + 2 eta cos(k - theta))."""
    return Om ** 2 * (1 + eta ** 2 + 2 * eta * np.cos(k - th))


# ----------------------------------------------------------------------
# 2x2 algebra, vectorized over leading axes
# ----------------------------------------------------------------------
def lam2(H):
    return -(H[..., 0, 0] * H[..., 1, 1] - H[..., 0, 1] * H[..., 1, 0])


def selected_root(H):
    lam = np.sqrt(lam2(H) + 0j)
    flip = (lam.imag < 0) | ((lam.imag == 0) & (lam.real < 0))
    return np.where(flip, -lam, lam)


def symbol(H, lam=None):
    """Projector P(k) on the occupied right eigenvector."""
    if lam is None:
        lam = selected_root(H)
    Hd = np.conj(np.swapaxes(H, -1, -2))
    HHd = H @ Hd
    l2 = np.abs(lam) ** 2
    D = 2 * l2 + np.real(np.trace(HHd, axis1=-2, axis2=-1))
    eye = np.eye(2)
    P = (l2[..., None, None] * eye + np.conj(lam)[..., None, None] * H
         + lam[..., None, None] * Hd + HHd) / D[..., None, None]
    return P


def overlap_formula(H):
    """Closed-form overlap r at an IDP (lambda^2 real > 0)."""
    e2 = np.abs(lam2(H))
    t = np.real(np.trace(H @ np.conj(np.swapaxes(H, -1, -2)), axis1=-2, axis2=-1))
    return np.sqrt(np.maximum(0.0, (t - 2 * e2) / (t + 2 * e2)))


def overlap_direct(H):
    """|<u_+|u_->| of the two normalized right eigenvectors (by eig)."""
    w, v = np.linalg.eig(H)
    v = v / np.linalg.norm(v, axis=-2, keepdims=True)
    return abs(np.vdot(v[:, 0], v[:, 1]))


# ----------------------------------------------------------------------
# special points: zeros of Im lambda^2 and near-real zeros of lambda^2
# ----------------------------------------------------------------------
def im_zeros(hk, n=200001, lo=-PI, hi=PI):
    """Zeros of Im lambda_k^2 on [lo, hi) (scan + bisection)."""
    ks = np.linspace(lo, hi, n)
    f = lam2(hk(ks)).imag
    s = np.sign(f)
    idx = np.nonzero(s[:-1] * s[1:] < 0)[0]
    out = []
    for i in idx:
        a, b = ks[i], ks[i + 1]
        fa = f[i]
        for _ in range(200):
            m = 0.5 * (a + b)
            fm = lam2(hk(np.array(m))).imag
            if fa * fm <= 0:
                b = m
            else:
                a, fa = m, fm
            if b - a < 1e-16:
                break
        out.append(0.5 * (a + b))
    return out


def complex_zeros(hk, n=20001, tol_im=0.2):
    """Zeros z of lambda^2(k) near the real axis (Newton from local minima of
    |lambda^2| on a real grid).  Returns the list of z."""
    ks = np.linspace(-PI, PI, n, endpoint=False)
    f = np.abs(lam2(hk(ks)))
    mins = [i for i in range(n) if f[i] <= f[i - 1] and f[i] <= f[(i + 1) % n] and f[i] < 0.5]
    out = []
    for i in mins:
        z = complex(ks[i])
        for _ in range(100):
            h = 1e-6
            g = complex(lam2(hk(np.array(z))))
            dg = complex((lam2(hk(np.array(z + h))) - lam2(hk(np.array(z - h)))) / (2 * h))
            if dg == 0:
                break
            dz = g / dg
            z -= dz
            # Discard divergent Newton seeds before trigonometric overflow.
            if not np.isfinite(z) or abs(z.imag) > 100:
                break
            if abs(dz) < 1e-15:
                break
        if abs(z.imag) < tol_im and abs(complex(lam2(hk(np.array(z))))) < 1e-10:
            zr = (z.real + PI) % (2 * PI) - PI
            if all(abs(zr - w.real) > 1e-9 or abs(z.imag - w.imag) > 1e-9 for w in out):
                out.append(complex(zr, z.imag))
    return out


# ----------------------------------------------------------------------
# quadrature on the circle, cut at the breakpoints and graded towards them
# ----------------------------------------------------------------------
_GL = {}


def gl(m):
    if m not in _GL:
        _GL[m] = np.polynomial.legendre.leggauss(m)
    return _GL[m]


def circle_nodes(breaks, h=0.004, m=20, levels=26, ratio=0.5):
    """Nodes and weights (weights include 1/2pi) of composite Gauss-Legendre on
    the circle [-pi, pi), cut at the points `breaks` (each arc end is a
    breakpoint; panels graded geometrically towards it down to
    h*ratio^levels).  Returns (k, w)."""
    b = sorted(set(((x + PI) % (2 * PI)) - PI for x in breaks))
    if not b:
        arcs = [(-PI, PI, False)]
    else:
        arcs = [(b[i], b[i + 1], True) for i in range(len(b) - 1)] + [(b[-1], b[0] + 2 * PI, True)]
    t, wt = gl(m)
    pans = []
    for (a, c, graded) in arcs:
        L = c - a
        if L <= 0:
            continue
        if graded:
            he = min(h, L / 4)
            # towards a
            for j in range(levels):
                pans.append((a + he * ratio ** (j + 1), he * ratio ** j - he * ratio ** (j + 1)))
            pans.append((a, he * ratio ** levels))
            for j in range(levels):
                pans.append((c - he * ratio ** j, he * ratio ** j - he * ratio ** (j + 1)))
            pans.append((c - he * ratio ** levels, he * ratio ** levels))
            lo, hi = a + he, c - he
        else:
            lo, hi = a, c
        npan = max(1, int(math.ceil((hi - lo) / h)))
        hp = (hi - lo) / npan
        for i in range(npan):
            pans.append((lo + i * hp, hp))
    x0 = np.array([p[0] for p in pans])
    hw = np.array([p[1] for p in pans])
    k = (x0[:, None] + 0.5 * hw[:, None] * (t[None, :] + 1)).ravel()
    w = (0.5 * hw[:, None] * wt[None, :]).ravel() / (2 * PI)
    return k, w


def fourier_blocks(hk, ell, breaks, h=None, m=20, levels=26, chunk=4000):
    """P_n, n = 0..ell-1, shape (ell, 2, 2)."""
    if h is None:
        h = min(0.004, 6.0 / ell)
    k, w = circle_nodes(breaks, h=h, m=m, levels=levels)
    P = symbol(hk(k)) * w[:, None, None]
    n = np.arange(ell)
    out = np.zeros((ell, 2, 2), complex)
    for s in range(0, len(k), chunk):
        E = np.exp(1j * np.outer(n, k[s:s + chunk]))
        out += np.einsum('nk,kab->nab', E, P[s:s + chunk])
    return out


def corr_matrix(blocks):
    ell = blocks.shape[0]
    full = np.empty((2 * ell - 1, 2, 2), complex)
    full[ell - 1:] = blocks
    full[:ell - 1] = np.conj(np.swapaxes(blocks[1:][::-1], -1, -2))
    j = np.arange(ell)
    D = j[:, None] - j[None, :] + ell - 1
    C = full[D]                                   # (ell, ell, 2, 2)
    return C.transpose(0, 2, 1, 3).reshape(2 * ell, 2 * ell)


def hbin(v):
    v = np.clip(v, 1e-300, 1 - 1e-16)
    out = -v * np.log(v) - (1 - v) * np.log1p(-v)
    out[(v <= 1e-300) | (v >= 1 - 1e-16)] = 0.0
    return out


def entropy(hk, ell, breaks, **kw):
    B = fourier_blocks(hk, ell, breaks, **kw)
    ev = np.linalg.eigvalsh(corr_matrix(B))
    return float(np.sum(hbin(ev))), ev


def breakpoints(hk, extra=()):
    """Zeros of Im lambda^2 (jumps or smooth crossings), real parts of the
    near-real zeros of lambda^2, and the extra points."""
    b = list(im_zeros(hk)) + [z.real for z in complex_zeros(hk)] + list(extra)
    return b


# ----------------------------------------------------------------------
# continuum functions
# ----------------------------------------------------------------------
_SINE = {}


def sine_gammas(x):
    """Eigenvalues of the sine kernel sin(u-v)/(pi(u-v)) on [0, x] (Nystrom)."""
    key = round(float(x), 12)
    if key not in _SINE:
        n = max(60, int(1.5 * x) + 60)
        t, wt = gl(n)
        u = 0.5 * x * (t + 1)
        w = 0.5 * x * wt
        d = u[:, None] - u[None, :]
        with np.errstate(invalid='ignore', divide='ignore'):
            K = np.where(d == 0, 1 / PI, np.sin(d) / (PI * d))
        sw = np.sqrt(w)
        ev = np.linalg.eigvalsh(sw[:, None] * K * sw[None, :])
        _SINE[key] = np.clip(ev, 0.0, 1.0)
    return _SINE[key]


def nu_minus(g, r):
    return 0.5 * (1 - np.sqrt(np.maximum(0.0, 1 - 4 * g * (1 - g) * (1 - r * r))))


def G_r(x, r):
    """Step-result crossover G_r(x) = 2 sum_a h(nu_-(gamma_a(x)))."""
    if x <= 0:
        return 0.0
    return float(2 * np.sum(hbin(nu_minus(sine_gammas(x), r))))


def W(x):
    """Scaling-limit function W(x) = lim_{r->1} G_r(x)/c(r)."""
    from scipy.special import sici
    si, ci = sici(2 * x)
    return PI * x * (1 - 2 / PI * si) + 2 * math.sin(x) ** 2 + 0.5772156649015329 + math.log(2 * x) - ci


def li2(u):
    if u > 0.5:
        if u >= 1.0:
            return PI * PI / 6
        return PI * PI / 6 - math.log(u) * math.log(1 - u) - li2(1 - u)
    if u < -0.5:
        return 0.5 * li2(u * u) - li2(-u)
    s, p = 0.0, 1.0
    for n in range(1, 400):
        p *= u
        s += p / (n * n)
    return s


def B1(r):
    """Xiao-Ryu coefficient of one jump."""
    c = math.sqrt(max(0.0, 1 - r * r))
    z = (1 - c) / (1 + c)
    return 4 / PI ** 2 * (li2(1 - c) + PI ** 2 / 24 * (3 * c - 1)
                           + (1 + c) / 2 * (li2(-z) - li2(z)))


# ----------------------------------------------------------------------
# The three paths of the lossy sawtooth chain, at J = Omega = 1, eta = 1/2
# unless stated.
#   A (annihilation):   theta = pi/2, Delta = -2J cos k*, kappa = 2 r0 |t_0|
#   B (non-trivial EP): theta = pi/2, Delta = -2J cos k*, kappa^2/4 = |t_0|^2 - 2 A1 sin k*,
#                       A1 = 2 eta Omega^2 sin(theta)   [eps_pm^2 = (2 +- 1) A1 sin k*]
#   C (trivial EP):     theta = 0,    Delta = -2J cos k*, kappa^2/4 = |t_{k*}|^2 - 2 sin k*
# Each function returns (hk, params) with hk(k) the traceless Bloch block.
# ----------------------------------------------------------------------
def path_A(ks, r0=0.5, J=1.0, Om=1.0, eta=0.5, th=PI / 2):
    kap = 2 * r0 * math.sqrt(t2(0.0, Om, eta, th))
    Dl = -2 * J * math.cos(ks)
    p = dict(J=J, Om=Om, eta=eta, th=th, Dl=Dl, kap=kap)
    return (lambda k: saw_block(k, **p)), p


def path_B(ks, J=1.0, Om=1.0, eta=0.5, th=PI / 2):
    A1 = 2 * eta * Om ** 2 * math.sin(th)
    kap = 2 * math.sqrt(t2(0.0, Om, eta, th) - 2 * A1 * math.sin(ks))
    Dl = -2 * J * math.cos(ks)
    p = dict(J=J, Om=Om, eta=eta, th=th, Dl=Dl, kap=kap)
    return (lambda k: saw_block(k, **p)), p


def path_C(ks, J=1.0, Om=1.0, eta=0.5, th=0.0):
    kap = 2 * math.sqrt(t2(ks, Om, eta, th) - 2 * math.sin(ks))
    Dl = -2 * J * math.cos(ks)
    p = dict(J=J, Om=Om, eta=eta, th=th, Dl=Dl, kap=kap)
    return (lambda k: saw_block(k, **p)), p


def saw_overlaps(ks, p):
    """Overlaps r_+ (IDP at +k*) and r_- (IDP at -k*) of the sawtooth: r = kappa / (2 |t|)."""
    tp = math.sqrt(t2(ks, p['Om'], p['eta'], p['th']))
    tm = math.sqrt(t2(-ks, p['Om'], p['eta'], p['th']))
    return p['kap'] / (2 * tp), p['kap'] / (2 * tm)
