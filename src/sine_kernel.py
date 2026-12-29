"""Independent continuum tools for the sine kernel and its crossover functions.

Sine-kernel spectrum by the prolate-spheroidal route (Bouwkamp / Xiao-Rokhlin-Yarvin), not Nystrom:
  * the sine kernel sin(u-u')/[pi(u-u')] on [0, x] is, after u = x(1+s)/2, the band-limiting operator
    Q_c with kernel sin(c(s-t))/[pi(s-t)] on [-1, 1], c = x/2;
  * Q_c commutes with the prolate operator L_c = -d/ds (1-s^2) d/ds + c^2 s^2; in normalized Legendre
    polynomials Pbar_k = sqrt(k+1/2) P_k, L_c is a symmetric five-diagonal matrix that splits into two
    symmetric tridiagonal ones (even / odd k); its eigenvectors are the Legendre coefficients beta_k of
    the prolate functions psi_n;
  * the eigenvalue mu_n of F_c (kernel e^{icst} on [-1,1]) follows from the coefficients alone:
        even n: mu_n = sqrt(2) beta_0 / psi_n(0),
        odd n : mu_n = i (2c/3) sqrt(3/2) beta_1 / psi_n'(0),
    and gamma_n = (c / 2 pi) |mu_n|^2  (Q_c = (c/2pi) F_c^* F_c).

Everything else (B(r), Upsilon(r), W(x), U(x)) is computed here from its definition by adaptive
quadrature.
"""
import math

import numpy as np
from scipy.integrate import quad
from scipy.linalg import eigh_tridiagonal
from scipy.special import psi as digamma
from scipy.special import sici, spence

PI = math.pi
EULER = 0.57721566490153286061


# ----------------------------------------------------------------------------------------------
# sine-kernel spectrum (prolate route)
# ----------------------------------------------------------------------------------------------
_CACHE = {}


def _legendre_at0(N):
    """P_k(0) and P_k'(0) for k = 0..N-1 (exact recurrences)."""
    p0 = np.zeros(N)
    p0[0] = 1.0
    for k in range(0, N - 2, 2):
        p0[k + 2] = -(k + 1.0) / (k + 2.0) * p0[k]
    dp0 = np.zeros(N)
    for k in range(1, N, 2):
        dp0[k] = k * p0[k - 1]             # P_k'(0) = k P_{k-1}(0)
    return p0, dp0


def sine_eigs(x, extra=60, Nfac=1.0, nleg=None):
    """Eigenvalues gamma_n(x), n = 0, 1, ..., of the sine kernel on [0, x], in decreasing order.

    Returns the first nkeep = floor(2c/pi) + extra eigenvalues (c = x/2); the ones beyond are below
    ~1e-40 for extra = 60 (checked by the caller with the trace identity)."""
    key = (round(float(x), 13), extra, Nfac, nleg)
    if key in _CACHE:
        return _CACHE[key]
    c = 0.5 * float(x)
    nkeep = int(2 * c / PI) + extra
    if nleg is None:
        N = int(Nfac * (2 * nkeep + 1.5 * c + 120))
    else:
        N = int(nleg)
    N += N % 2                                     # even total size: N/2 even and N/2 odd modes
    k = np.arange(N + 3, dtype=float)
    alpha = np.zeros_like(k)
    alpha[1:] = k[1:] / np.sqrt((2 * k[1:] - 1) * (2 * k[1:] + 1))
    kk = k[:N]
    diag = kk * (kk + 1) + c * c * (alpha[1:N + 1] ** 2 + alpha[:N] ** 2)
    off = c * c * alpha[1:N + 1] * alpha[2:N + 2]      # coupling (k, k+2)
    p0, dp0 = _legendre_at0(N)
    norm = np.sqrt(kk + 0.5)
    out = []
    for par in (0, 1):
        d = diag[par::2]
        e = off[par::2][:len(d) - 1]
        chi, V = eigh_tridiagonal(d, e)
        if par == 0:
            val = (norm[0::2] * p0[0::2]) @ V          # psi_n(0)
            mu = math.sqrt(2.0) * V[0, :] / val
        else:
            val = (norm[1::2] * dp0[1::2]) @ V         # psi_n'(0)
            mu = (2 * c / 3.0) * math.sqrt(1.5) * V[0, :] / val
        g = (c / (2 * PI)) * mu ** 2
        out.append((chi, g))
    # interleave: n even <- even block (ascending chi), n odd <- odd block
    ne = (nkeep + 1) // 2
    no = nkeep // 2
    ge = out[0][1][:ne]
    go = out[1][1][:no]
    g = np.empty(ne + no)
    g[0::2] = ge
    g[1::2] = go
    res = np.clip(g, 0.0, 1.0)
    _CACHE[key] = res
    return res


# ----------------------------------------------------------------------------------------------
# binary entropy, map gamma -> nu_r
# ----------------------------------------------------------------------------------------------
def hb(v):
    v = np.asarray(v, dtype=float)
    out = np.zeros_like(v)
    m = (v > 0) & (v < 1)
    vm = v[m]
    out[m] = -vm * np.log(vm) - (1 - vm) * np.log1p(-vm)
    return out


def nu_of_gamma(g, r):
    """nu_r(gamma) = [1 - sqrt(1 - 4 (1-r^2) gamma (1-gamma))]/2, in the stable form."""
    g = np.asarray(g, dtype=float)
    q = (1 - r * r) * g * (1 - g)
    q = np.clip(q, 0.0, 0.25)
    return 2 * q / (1 + np.sqrt(1 - 4 * q))


def G(x, r, **kw):
    if x <= 0:
        return 0.0
    g = sine_eigs(x, **kw)
    return float(2 * np.sum(hb(nu_of_gamma(g, r))))


def W_closed(x):
    """W(x) = ln 2x + gamma_E + 1 - Ci(2x) - cos 2x + pi x [1 - (2/pi) Si(2x)]."""
    si, ci = sici(2 * x)
    return math.log(2 * x) + EULER + 1 - ci - math.cos(2 * x) + PI * x * (1 - 2 / PI * si)


def W_from_eigs(x, **kw):
    g = sine_eigs(x, **kw)
    return float(PI ** 2 * np.sum(g * (1 - g)))


def W_integral(x):
    """Third route: W/pi^2 = Tr(K - K^2) = 2 [x F(x) + int_0^x u f(u) du], f(t) = sin^2 t/(pi t)^2,
    F(a) = int_a^inf f(t) dt.  Computed by adaptive quadrature (tail of F in closed form)."""
    f = lambda t: (math.sin(t) / t) ** 2 / PI ** 2 if t != 0 else 1 / PI ** 2

    def F(a):
        # int_a^inf sin^2 t / t^2 dt = sin^2 a / a + int_a^inf sin 2t / t dt = sin^2 a/a + pi/2 - Si(2a)
        si, _ = sici(2 * a)
        return (math.sin(a) ** 2 / a + PI / 2 - si) / PI ** 2
    I1 = quad(lambda u: u * f(u), 0, x, limit=400, epsabs=1e-15, epsrel=1e-14)[0]
    return PI ** 2 * 2 * (x * F(x) + I1)


def W_slope_closed(x):
    """x dW/dx = 2 sin^2 x + x [pi - 2 Si(2x)]  (derivative of the closed form)."""
    si, _ = sici(2 * x)
    return 2 * math.sin(x) ** 2 + x * (PI - 2 * si)


def U_from_eigs(x, **kw):
    g = sine_eigs(x, **kw)
    q = g * (1 - g)
    q = q[q > 0]
    return float(PI ** 2 * np.sum(q * np.log(1 / q)))


# ----------------------------------------------------------------------------------------------
# Xiao-Ryu coefficient B(r): three independent evaluations
# ----------------------------------------------------------------------------------------------
def B_quad(r):
    """Quadrature definition: B = (1/pi^2) int_0^1 h(nu_r(g)) / [g (1-g)] dg, with g = e^{-u} on [0, 1/2] and
    the symmetry g <-> 1-g:  B = (2/pi^2) int_{ln 2}^inf h(nu_r(e^{-u})) / (1 - e^{-u}) du."""
    def f(u):
        g = math.exp(-u)
        return float(hb(nu_of_gamma(np.array([g]), r))[0]) / (1 - g)
    val = quad(f, math.log(2), 60, limit=500, epsabs=1e-16, epsrel=1e-13)[0]
    val += quad(f, 60, 800, limit=200, epsabs=1e-18)[0]
    return 2 / PI ** 2 * val


def B_xr_integral(r):
    """Xiao-Ryu Eq. (14) at n = 1, sin(theta) = r:
       zeta_1 = (2/pi^2) int_{E}^inf de cos(th) tanh(e/2)/sqrt(tanh^2(e/2) - sin^2 th) h(1/(1+e^{-e})).
    With tau = tanh(e/2), tau = sqrt(r^2 + w^2): zeta_1 = (4 c/pi^2) int_0^c h((1+tau)/2)/(c^2 - w^2) dw,
    c = cos(theta) = sqrt(1 - r^2)."""
    c = math.sqrt(max(0.0, 1 - r * r))
    if c == 0:
        return 0.0

    def f(w):
        tau = math.sqrt(r * r + w * w)
        g = 0.5 * (1 + tau)
        one_minus_g = 0.5 * (c * c - w * w) / (1 + tau)      # (1 - tau)/2 without cancellation
        if one_minus_g <= 0:
            return 0.0
        h = -g * math.log(g) - one_minus_g * math.log(one_minus_g)
        return h / (c * c - w * w)
    val = quad(f, 0, c, limit=500, epsabs=1e-16, epsrel=1e-13, points=[0.5 * c, 0.9 * c, 0.99 * c])[0]
    return 4 * c / PI ** 2 * val


def li2(x):
    """Dilogarithm Li_2(x) for real x <= 1 via scipy's spence: Li_2(x) = spence(1 - x)."""
    return float(spence(1.0 - x))


def B_xr_closed(r):
    """Xiao-Ryu end-matter Eq. (17), n = 1, cos(theta) = sqrt(1-r^2), tan^2(theta/2) = (1-c)/(1+c)."""
    c = math.sqrt(max(0.0, 1 - r * r))
    z = (1 - c) / (1 + c)
    return 4 / PI ** 2 * (li2(1 - c) + PI ** 2 / 24 * (3 * c - 1) + (1 + c) / 2 * (li2(-z) - li2(z)))


def B_series(r, mmax=4000):
    """Series representation: (4/pi^2) sum_m T^{m+1}/((2m+1)(2m+2)) [ln(1/T)/2 + 1/(2m+1) + 1/(2m+2)]."""
    T = 1 - r * r
    if T <= 0:
        return 0.0
    L = math.log(1 / T)
    s = 0.0
    for m in range(mmax):
        t = T ** (m + 1) / ((2 * m + 1) * (2 * m + 2)) * (0.5 * L + 1 / (2 * m + 1) + 1 / (2 * m + 2))
        s += t
        if t < 1e-19 * max(s, 1e-300) and m > 10:
            break
    return 4 / PI ** 2 * s


# ----------------------------------------------------------------------------------------------
# Upsilon(r): digamma integral
# ----------------------------------------------------------------------------------------------
def upsilon_digamma(r):
    """Upsilon(r) = -(2/pi) int_R db Re psi((1+ib)/2) h(nu_r(1/(1+e^{pi b}))); even integrand."""
    def f(b):
        g = 1.0 / (1.0 + math.exp(PI * b)) if b < 700 / PI else 0.0
        hv = float(hb(nu_of_gamma(np.array([g]), r))[0])
        return float(np.real(digamma(0.5 + 0.5j * b))) * hv
    val = 0.0
    edges = [0, 1, 2, 4, 8, 16, 32, 64]
    for a, b in zip(edges[:-1], edges[1:]):
        val += quad(f, a, b, limit=400, epsabs=1e-16, epsrel=1e-13)[0]
    return -(4 / PI) * val


# ----------------------------------------------------------------------------------------------
# limiting forms of G
# ----------------------------------------------------------------------------------------------
def G_small_onemode(x, r):
    """2 h(nu_r(x/pi)), the one-mode form."""
    return float(2 * hb(nu_of_gamma(np.array([x / PI]), r))[0])


def G_small_crude(x, r):
    """2 h[(1-r^2) x/pi], the small-x approximation."""
    return float(2 * hb(np.array([(1 - r * r) * x / PI]))[0])


def G_large(x, B, Ups):
    return 2 * B * math.log(2 * x) + Ups
