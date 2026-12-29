"""Shared standalone utilities for the open-boundary verification checks.

Model: H_k = [[w_k, t_k], [t_k^*, Delta - i kappa]],
w_k = -2J cos k, t_k = Omega (1 + eta e^{i(theta - k)}).
Occupied state = normalized right eigenvector of the slower mode (Im lambda >= 0),
u = (t_k, lambda_k - d_k)/N, d_k = (w_k - Delta + i kappa)/2.

Block correlation matrix C_A[(j,a),(j',b)] = int dk/(2 pi) e^{ik(j-j')} P(k)_{ab},
evaluated by composite Gauss-Legendre quadrature with breakpoints at the IDPs and k = 0.
"""
import numpy as np
from numpy.polynomial.legendre import leggauss

PI = np.pi


class Chain:
    def __init__(self, J=1.0, Om=1.0, eta=0.5, theta=np.pi / 2, kappa=None, r0=None,
                 kstar=None, q=None):
        self.J, self.Om, self.eta, self.theta = J, Om, eta, theta
        t0 = abs(Om * (1 + eta * np.exp(1j * theta)))
        self.t0 = t0
        if kappa is None:
            kappa = 2 * r0 * t0
        self.kappa = kappa
        # detuning: Delta = -2J cos k*  (two IDPs) or -2J cosh q (gapped)
        self.kstar = kstar
        self.q = q
        if kstar is not None:
            self.Delta = -2 * J * np.cos(kstar)
        elif q is not None:
            self.Delta = -2 * J * np.cosh(q)
        else:
            raise ValueError

    def w_minus_Delta(self, k):
        """w_k - Delta computed without cancellation."""
        J = self.J
        if self.kstar is not None:
            ks = self.kstar
            return 4 * J * np.sin((k - ks) / 2) * np.sin((k + ks) / 2)
        # gapped: 2J(cosh q - cos k) = 2J[(cosh q -1) + 2 sin^2(k/2)]
        return 2 * J * (2 * np.sinh(self.q / 2) ** 2 + 2 * np.sin(k / 2) ** 2)

    def tk(self, k):
        return self.Om * (1 + self.eta * np.exp(1j * (self.theta - k)))

    def lam(self, k):
        k = np.asarray(k, dtype=float)
        d = (self.w_minus_Delta(k) + 1j * self.kappa) / 2
        t = self.tk(k)
        lam2 = d * d + np.abs(t) ** 2
        lam = np.sqrt(lam2)
        lam = np.where(lam.imag < 0, -lam, lam)
        return lam, d, t

    def u_plus(self, k):
        lam, d, t = self.lam(k)
        v1 = t
        v2 = lam - d
        n = np.sqrt(np.abs(v1) ** 2 + np.abs(v2) ** 2)
        return np.stack([v1 / n, v2 / n], axis=-1)  # (..., 2)

    def u_minus(self, k):
        lam, d, t = self.lam(k)
        v1 = t
        v2 = -lam - d
        n = np.sqrt(np.abs(v1) ** 2 + np.abs(v2) ** 2)
        return np.stack([v1 / n, v2 / n], axis=-1)

    def hk(self, k):
        w = -2 * self.J * np.cos(k)
        t = self.tk(k)
        return np.array([[w, t], [np.conj(t), self.Delta - 1j * self.kappa]])

    def breakpoints(self):
        bps = [0.0]
        if self.kstar is not None and self.kstar > 0:
            bps += [self.kstar, -self.kstar]
        return sorted(set(bps))


def gl_nodes(breaks, ell, n_gl=32, hmax=0.05, grade=12):
    """Composite Gauss-Legendre on [-pi, pi] with given interior breakpoints.
    Panel width <= min(hmax, 8/ell); geometric grading towards each breakpoint."""
    pts = sorted(set([-PI, PI] + [b for b in breaks if -PI < b < PI]))
    h = min(hmax, 8.0 / max(ell, 1))
    x0, w0 = leggauss(n_gl)
    K, W = [], []
    for a, b in zip(pts[:-1], pts[1:]):
        L = b - a
        npan = max(1, int(np.ceil(L / h)))
        edges = list(np.linspace(a, b, npan + 1))
        # graded refinement inside the first and last panels
        e0 = [a + (edges[1] - a) * 2.0 ** (-g) for g in range(grade, 0, -1)]
        e1 = [b - (b - edges[-2]) * 2.0 ** (-g) for g in range(1, grade + 1)]
        allb = sorted(set([a] + e0 + edges[1:-1] + e1[::-1] + [b]))
        for p, qq in zip(allb[:-1], allb[1:]):
            K.append((qq - p) / 2 * x0 + (qq + p) / 2)
            W.append((qq - p) / 2 * w0)
    return np.concatenate(K), np.concatenate(W)


def blocks(chain, ell, n_gl=32, hmax=0.05, grade=12, ufun=None):
    """P_d = int dk/2pi e^{ikd} P(k), d = 0..(ell-1)."""
    k, w = gl_nodes(chain.breakpoints(), ell, n_gl, hmax, grade)
    u = chain.u_plus(k) if ufun is None else ufun(k)
    P = (u[:, :, None] * np.conj(u[:, None, :])) * (w / (2 * PI))[:, None, None]  # (nk,2,2)
    d = np.arange(0, ell)
    ph = np.exp(1j * np.outer(d, k))  # (ell, nk)
    Pd = (ph @ P.reshape(len(k), 4)).reshape(ell, 2, 2)
    return Pd


def CA_from_blocks(Pd, ell):
    C = np.zeros((2 * ell, 2 * ell), dtype=complex)
    for j in range(ell):
        for jp in range(ell):
            dd = j - jp
            B = Pd[dd] if dd >= 0 else np.conj(Pd[-dd]).T
            C[2 * j:2 * j + 2, 2 * jp:2 * jp + 2] = B
    return C


def CA_fast(Pd, ell):
    idx = np.arange(ell)
    D = idx[:, None] - idx[None, :]
    Bpos = Pd[np.abs(D)]  # (ell,ell,2,2)
    Bneg = np.conj(np.swapaxes(Pd[np.abs(D)], -1, -2))
    B = np.where((D >= 0)[:, :, None, None], Bpos, Bneg)
    return B.transpose(0, 2, 1, 3).reshape(2 * ell, 2 * ell)


def hvn(nu):
    nu = np.clip(np.real(nu), 0, 1)
    out = np.zeros_like(nu)
    m = (nu > 0) & (nu < 1)
    x = nu[m]
    out[m] = -x * np.log(x) - (1 - x) * np.log1p(-x)
    return out


def hren(nu, n):
    nu = np.clip(np.real(nu), 0, 1)
    if n == 1:
        return hvn(nu)
    if np.isinf(n):
        return -np.log(np.maximum(nu, 1 - nu))
    return np.log(nu ** n + (1 - nu) ** n) / (1 - n)


def entropy_from_C(C, n=1):
    ev = np.linalg.eigvalsh(C)
    return float(np.sum(hren(ev, n))), ev


def block_entropy(chain, ell, n=1, **kw):
    Pd = blocks(chain, ell, **kw)
    C = CA_fast(Pd, ell)
    return entropy_from_C(C, n)


# ---------------- sine kernel ----------------
def sine_kernel_eigs(x, N=None):
    if N is None:
        N = max(60, int(1.5 * x) + 60)
    u, w = leggauss(N)
    u = (u + 1) * x / 2
    w = w * x / 2
    D = u[:, None] - u[None, :]
    with np.errstate(invalid='ignore', divide='ignore'):
        Kmat = np.sin(D) / (PI * D)
    np.fill_diagonal(Kmat, 1 / PI)
    sw = np.sqrt(w)
    M = sw[:, None] * Kmat * sw[None, :]
    g = np.linalg.eigvalsh(M)
    return np.clip(g, 0, 1)


def nu_of_gamma(g, r):
    T = 1 - r * r
    p = T * g * (1 - g)
    return 2 * p / (1 + np.sqrt(np.maximum(1 - 4 * p, 0)))


def G_rn(x, r, n=1, N=None):
    g = sine_kernel_eigs(x, N)
    return 2 * float(np.sum(hren(nu_of_gamma(g, r), n)))


def zeta2_integral(r, n=1):
    """2 zeta_n(r) = (2/pi^2) int_0^1 h_n(nu(y;r)) / (y(1-y)) dy (density route)."""
    from scipy.integrate import quad
    f = lambda y: float(hren(np.array([nu_of_gamma(np.array(y), r)]), n)[0]) / (y * (1 - y))
    # symmetric about 1/2
    v, e = quad(f, 0, 0.5, limit=400, epsabs=1e-15, epsrel=1e-13, points=[0.25])
    return 2 / PI ** 2 * 2 * v


def zeta2_closed(r, n):
    T = 1 - r * r
    if np.isinf(n):
        from mpmath import polylog
        return 2 / PI ** 2 * float(polylog(2, T))
    s = 0.0
    for j in range(1, n // 2 + 1):
        s += np.arcsin(np.sqrt(T) * np.cos((2 * j - 1) * PI / (2 * n))) ** 2
    return 8 / (PI ** 2 * (n - 1)) * s


def report(name, ok, detail):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
    return ok
