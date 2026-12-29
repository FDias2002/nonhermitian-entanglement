"""Helpers for two-band scans: memory-lean block-Toeplitz correlation matrix,
entropy routine returning eigenvalues, resumable point store, and the models
used in the universality checks.
"""
import json
import math
import os
import time

import numpy as np
import scipy.linalg as sla

import idplib as L  # noqa: E402

PI = math.pi
HERE = os.path.dirname(os.path.abspath(__file__))


# ----------------------------------------------------------------------
# correlation matrix and entropy
# ----------------------------------------------------------------------
def corr_matrix_lean(blocks):
    """Same matrix as idplib.corr_matrix, filled in place (one 2l x 2l array).
    Index of orbital a of cell i: 2 i + a."""
    ell = blocks.shape[0]
    C = np.empty((2 * ell, 2 * ell), complex, order="F")   # Fortran order: LAPACK works in place, no copy
    for a in range(2):
        for b in range(2):
            col = blocks[:, a, b]                       # P_n[a,b], n >= 0
            row = np.conj(blocks[:, b, a])              # P_{-n}[a,b] = conj(P_n[b,a])
            # Toeplitz T[i,j] = c_{i-j}
            T = sla.toeplitz(col, row)
            C[a::2, b::2] = T
    return C


def fourier_blocks_sel(hk, ell, breaks, k0=None, ks=0.0, h=None, m=20, levels=26, chunk=4000,
                       wfix=1e-6, stats=None):
    """idplib.fourier_blocks with a safeguard on the choice of the root.

    Where lambda_k^2 is real and positive (an IDP, or the merger point) the
    sign of Im lambda_k^2, which selects the root, is below rounding at the
    quadrature nodes closest to that point (the graded mesh has nodes at
    1e-13 from each breakpoint, and Im(t_k t_k^*) is not exactly zero in
    floating point).  With idplib.selected_root alone a few nodes then get
    the other band.  Here the root at those nodes is fixed by continuity:
      ks = 0 (merger at k0): for |k - k0| < wfix, sign(Re lambda) as at k0 +- 1e-4;
      ks > 0: for each IDP p = k0 +- ks with Re lambda_p^2 > 0, and
              |k - p| < min(1e-7, ks/10), sign(Re lambda) as at p -+ delta on
              the same side, delta = min(1e-4, ks/2).
    k0 = None switches the safeguard off (plain idplib behaviour)."""
    if h is None:
        h = min(0.004, 6.0 / ell)
    k, w = L.circle_nodes(breaks, h=h, m=m, levels=levels)
    H = hk(k)
    lam = L.selected_root(H)
    nfix = 0
    if k0 is not None:
        d = (k - k0 + PI) % (2 * PI) - PI
        sgn = np.sign(lam.real)
        if ks == 0:
            ref = L.selected_root(hk(np.array([k0 - 1e-4, k0 + 1e-4])))
            assert ref[0].real * ref[1].real > 0, "the selected root is not continuous through k0"
            bad = (np.abs(d) < wfix) & (sgn != np.sign(ref[0].real))
            nfix += int(bad.sum())
            lam = np.where(bad, -lam, lam)
        else:
            dl = min(1e-4, ks / 2)
            wf = min(1e-7, ks / 10)
            for sg in (+1, -1):
                p = sg * ks                                   # in the variable d
                if float(L.lam2(hk(np.array(k0 + p))).real) <= 0:
                    continue                                  # not an IDP
                rin = np.sign(L.selected_root(hk(np.array(k0 + p - sg * dl))).real)
                rout = np.sign(L.selected_root(hk(np.array(k0 + p + sg * dl))).real)
                assert rin * rout < 0, "no jump of the root at the IDP"
                near = np.abs(d - p) < wf
                inside = sg * (d - p) < 0
                want = np.where(inside, rin, rout)
                bad = near & (np.sign(lam.real) != want)
                nfix += int(bad.sum())
                lam = np.where(bad, -lam, lam)
    if stats is not None:
        stats["nfix"] = nfix
        stats["nnodes"] = len(k)
    P = L.symbol(H, lam) * w[:, None, None]
    n = np.arange(ell)
    out = np.zeros((ell, 2, 2), complex)
    if ell > 2048:
        chunk = min(chunk, 1000)                       # keeps the temporaries below 150 MB
    for s0 in range(0, len(k), chunk):
        E = np.exp(1j * np.outer(n, k[s0:s0 + chunk]))
        out += np.einsum('nk,kab->nab', E, P[s0:s0 + chunk])
    return out


def entropy_ev(hk, ell, breaks, k0=None, ks=0.0, **kw):
    """(S_1, eigenvalues of C_A).  k0, ks: merger momentum and half-separation,
    for the safeguard of fourier_blocks_sel (k0 = None: off)."""
    B = fourier_blocks_sel(hk, ell, breaks, k0=k0, ks=ks, **kw)
    C = corr_matrix_lean(B)
    del B
    ev = sla.eigvalsh(C, overwrite_a=True, check_finite=False)
    return float(np.sum(L.hbin(ev))), ev


def renyi(ev, nu):
    v = np.clip(ev, 0.0, 1.0)
    return float(np.sum(np.log(v ** nu + (1 - v) ** nu)) / (1 - nu))


# ----------------------------------------------------------------------
# resumable store: one json with scalars, one npz per point with eigenvalues
# ----------------------------------------------------------------------
class Store:
    def __init__(self, name):
        self.jpath = os.path.join(HERE, name + ".json")
        self.evdir = os.path.join(HERE, name + "_ev")
        os.makedirs(self.evdir, exist_ok=True)
        self.d = {}
        if os.path.exists(self.jpath):
            with open(self.jpath) as f:
                self.d = json.load(f)

    def has(self, key):
        return key in self.d

    def put(self, key, rec, ev=None):
        self.d[key] = rec
        if ev is not None:
            np.savez_compressed(os.path.join(self.evdir, key + ".npz"), ev=ev)
        tmp = self.jpath + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.d, f, indent=0, sort_keys=True)
        os.replace(tmp, self.jpath)

    def get(self, key):
        return self.d[key]

    def ev(self, key):
        return np.load(os.path.join(self.evdir, key + ".npz"))["ev"]


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ----------------------------------------------------------------------
# models (vectorized numpy, k may be an array); all return traceless blocks
# ----------------------------------------------------------------------
def _blk(k, a, b, c, d):
    k = np.asarray(k, dtype=complex)
    H = np.empty(k.shape + (2, 2), complex)
    H[..., 0, 0] = a
    H[..., 0, 1] = b
    H[..., 1, 0] = c
    H[..., 1, 1] = d
    return H


def chain_bondloss(ks, r0=0.5, J1=1.0, Dl=1.0, phi=PI / 4):
    """Dimerized chain with staggered potential and one bond-loss operator per
    cell; J2 = J1 cos k_*/cos phi,
    gamma = 2 r0 sqrt(Dl^2 + J1^2 tan^2 phi); IDPs at pi - phi +- k_*."""
    gam = 2 * r0 * math.sqrt(Dl ** 2 + (J1 * math.tan(phi)) ** 2)
    J2 = J1 * math.cos(ks) / math.cos(phi)
    p = dict(J1=J1, Dl=Dl, phi=phi, gam=gam, J2=J2, k0=PI - phi)

    def hk(k):
        k = np.asarray(k, dtype=complex)
        z = np.exp(1j * k)
        al = J1 + (J2 + 0.5j * gam * np.exp(-1j * phi)) / z
        be = J1 + (J2 + 0.5j * gam * np.exp(1j * phi)) * z
        return _blk(k, Dl + 0 * z, al, be, -Dl + 0 * z)
    return hk, p


def chain_bondloss_overlaps(ks, p):
    J1, Dl, phi, gam = p["J1"], p["Dl"], p["phi"], p["gam"]
    out = []
    for s in (+1, -1):
        e = Dl ** 2 + J1 ** 2 * (math.sin(ks) ** 2 + math.tan(phi) ** 2 * math.cos(ks) ** 2
                                 - s * math.tan(phi) * math.sin(2 * ks))
        out.append(gam / (2 * math.sqrt(e)))
    return tuple(out)


def chain_bondloss_cell2(ks, r0=0.5, J1=1.0, Dl=0.0, phi=PI / 4):
    """Same chain with the unit cell on the lossy bond, (b_j, -a_{j+1}):
    H' = U_k sx H sx U_k^+, U_k = diag(1, -e^{ik})."""
    hk0, p = chain_bondloss(ks, r0, J1, Dl, phi)

    def hk(k):
        k = np.asarray(k, dtype=complex)
        H = hk0(k)
        z = np.exp(1j * k)
        # sx H sx = [[H11, H10],[H01, H00]]; conjugation by diag(1, -z)
        return _blk(k, H[..., 1, 1], -H[..., 1, 0] / z, -H[..., 0, 1] * z, H[..., 0, 0])
    return hk, p


def ladder_g0(ks, r0=0.5, w0=1.0):
    c0 = 2 * w0 * r0 / math.sqrt(1 - r0 ** 2)

    def hk(k):
        k = np.asarray(k, dtype=complex)
        h = w0 + 1j * (np.cos(k) - math.cos(ks))
        return _blk(k, h, c0 + 0 * h, 0 * h, -h)
    return hk, dict(w0=w0, c0=c0, k0=0.0)


def comb(ks, r0=0.5, J=1.0, Om=1.0):
    kap = 2 * r0 * Om
    Dl = -2 * J * math.cos(ks)
    p = dict(J=J, Om=Om, eta=0.0, th=0.0, Dl=Dl, kap=kap)
    return (lambda k: L.saw_block(k, **p)), dict(p, k0=0.0)


def xr7(ks, r0=0.5, D=1.0, v=1.0):
    g = r0 * D
    m = v * math.cos(ks)

    def hk(k):
        k = np.asarray(k, dtype=complex)
        dz = D + 1j * (v * np.cos(k) - m)
        return _blk(k, dz, 1j * g + 0 * dz, 1j * g + 0 * dz, -dz)
    return hk, dict(D=D, v=v, g=g, k0=0.0)


def xrssh(ks, u=math.sqrt(0.4), g1=math.asinh(math.sqrt(0.8)), g2=0.0, t1=1.0, t2=1.0):
    mc = t1 * t2 * math.sinh(g1 + g2) / u
    m = mc * math.cos(ks)

    def hk(k):
        k = np.asarray(k, dtype=complex)
        hp = t1 * math.exp(-g1) + t2 * math.exp(g2) * np.exp(-1j * k)
        hm = t1 * math.exp(g1) + t2 * math.exp(-g2) * np.exp(1j * k)
        return _blk(k, m + 1j * u + 0 * hp, hp, hm, -m - 1j * u + 0 * hp)
    return hk, dict(u=u, g1=g1, g2=g2, m=m, mc=mc, k0=PI / 2)


def saw_cell2(p):
    """Sawtooth with the unit cell (b_j, a_{j+1}): a'_k = e^{ik} a_k, so
    t_k -> e^{ik} t_k (the interval is shifted by one site)."""
    def hk(k):
        k = np.asarray(k, dtype=complex)
        H = L.saw_block(k, **p)
        z = np.exp(1j * k)
        H2 = H.copy()
        H2[..., 0, 1] = H[..., 0, 1] * z
        H2[..., 1, 0] = H[..., 1, 0] / z
        return H2
    return hk


def overlap_at(hk, k):
    return float(L.overlap_formula(hk(np.array(k))))


# ----------------------------------------------------------------------
# registry: name -> builder(ks, r0) returning (hk, k0)
# ----------------------------------------------------------------------
def _saw(eta, th):
    def f(ks, r0):
        hk, p = L.path_A(ks, r0, eta=eta, th=th)
        return hk, 0.0
    return f


def _saw2(eta, th):
    def f(ks, r0):
        hk, p = L.path_A(ks, r0, eta=eta, th=th)
        return saw_cell2(p), 0.0
    return f


def _xrssh(ks, r0):
    u = XRSSH_U[round(r0, 6)]
    hk, p = xrssh(ks, u=u)
    return hk, PI / 2


XRSSH_U = {0.5: math.sqrt(0.4), 0.8: 1.169034277968965}   # u tuned so that r0 = 0.5, 0.8 at g1 = asinh(sqrt(0.8)), g2 = 0

MODELS = {
    "sawA": _saw(0.5, PI / 2),                 # main model, path A
    "saw_th0": _saw(0.5, 0.0),                 # no flux: c_1 = 0
    "saw_e08_th60": _saw(0.8, PI / 3),
    "saw_e03_th120": _saw(0.3, 2 * PI / 3),
    "sawA_cell2": _saw2(0.5, PI / 2),          # main model, cell (b_j, a_{j+1})
    "chain": lambda ks, r0: (chain_bondloss(ks, r0)[0], 3 * PI / 4),            # Dl = J1 = 1, phi = pi/4
    "chainD0": lambda ks, r0: (chain_bondloss(ks, r0, Dl=0.0)[0], 3 * PI / 4),  # Dl = 0, cell = lossless bond
    "chainD0_cell2": lambda ks, r0: (chain_bondloss_cell2(ks, r0, Dl=0.0)[0], 3 * PI / 4),  # cell = lossy bond
    "chain_cell2": lambda ks, r0: (chain_bondloss_cell2(ks, r0, Dl=1.0)[0], 3 * PI / 4),
    "ladder_g0": lambda ks, r0: (ladder_g0(ks, r0)[0], 0.0),
    "comb": lambda ks, r0: (comb(ks, r0)[0], 0.0),
    "xr7": lambda ks, r0: (xr7(ks, r0)[0], 0.0),
    "xrssh": _xrssh,
}


def breaks_for(hk, k0, ks):
    """Breakpoints: the two IDPs (or k0 at the merger), the other zeros of
    Im lambda^2 found by the scan, and the real parts of the near-real zeros of
    lambda^2; duplicates within 1e-9 removed."""
    cand = ([k0] if ks == 0 else [k0 - ks, k0 + ks])
    cand += list(L.im_zeros(hk)) + [z.real for z in L.complex_zeros(hk)]
    out = []
    for c in cand:
        c = (c + PI) % (2 * PI) - PI
        if all(min(abs(c - o), 2 * PI - abs(c - o)) > 1e-9 for o in out):
            out.append(c)
    return out


def point(name, r0, ell, ks, **kw):
    hk, k0 = MODELS[name](ks, r0)
    br = breaks_for(hk, k0, ks)
    t = time.time()
    stats = {}
    S, ev = entropy_ev(hk, ell, br, k0=k0, ks=ks, stats=stats, **kw)
    rp = rm = None
    if ks > 0:
        rp, rm = overlap_at(hk, k0 + ks), overlap_at(hk, k0 - ks)
        # an IDP needs Re lambda^2 > 0 at the zero of Im lambda^2
        ep = float(L.lam2(hk(np.array(k0 + ks))).real)
        em = float(L.lam2(hk(np.array(k0 - ks))).real)
    else:
        ep = em = float(L.lam2(hk(np.array(k0))).real)
        rp = rm = overlap_at(hk, k0)
    rec = dict(model=name, r0=r0, ell=ell, ks=ks, x=ell * ks, S=S, rp=rp, rm=rm,
               eps2p=ep, eps2m=em, nbreaks=len(br), nfix=stats.get('nfix'), dt=time.time() - t)
    return rec, ev


XFULL = [0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1, 1.4, 2, 3, 4, 5.5, 8, 11, 15, 20, 28, 40, 60, 100]
XSUB = [0.05, 0.1, 0.2, 0.5, 1, 2, 3, 5.5, 8, 20, 40, 60, 100]


def key(name, r0, ell, x):
    return "%s_r%.3f_l%d_x%g" % (name, r0, ell, x)
