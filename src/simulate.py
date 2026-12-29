#!/usr/bin/env python3
"""Standalone exact no-click simulation and verification suite for the
steady-state and relaxation claims (C1-C5) of the lossy sawtooth chain.

Model (default parameters unless noted):
  J = Omega = 1, eta = 1/2, theta = pi/2, r_0 = 0.5, kappa = 2 |t_0| r_0 = sqrt(5)/2,
  eps_0 = sqrt(|t_0|^2 - kappa^2/4), D = kappa J / (4 eps_0) = 1 / (2 sqrt(3)).
  Detuning: Delta = -2 J cos(k_*) (two IDPs), -2 J (merging), -2 J cosh(q) (gapped).
  Initial state for dynamics: all chain sites a_j filled (one fermion per cell),
  so v_0 = (1, 0)^T at every momentum k.

Method:
  0. Independent cross-check (L=64, ell=8): real-space evolution of the L occupied
     orbitals under expm(-i H_eff t) + QR re-orthonormalization vs exact per-momentum
     evolution under exp(-i M_k t) with twisted (APBC) momenta k_m = 2*pi*(m+1/2)/L,
     for both flux (theta=pi/2) and no-flux (theta=0). Agreement < 1e-12.
  1. C1 (steady state, two IDPs): machine-precision composite Gauss-Legendre
     quadrature split at k = +-k_* for 2x2 correlation blocks C(n), verifying 1/n
     envelope decay, oscillation wave number k_*, and exact two-jump asymptotics.
  2. C2 (steady state, merging & gapped): dense FFT for C(n), exact complex EP
     roots k_EP(q) of lambda_k^2 = 0, verifying n^{-3/2} exp(-n / xi_EP(q)) with
     finite xi_EP(0) = 2.8755 cells as q -> 0.
  3. C3 (dynamics, two IDPs): exact per-momentum no-click evolution of S_ell(t) for
     k_* in {0.1, 0.2, 0.4}, ell in {16, 32, 64, 128} on L=65536 (plus L-independence
     scan L in {1024..65536}), checking algebraic ell/(D k_* t) approach and
     quantifying both instantaneous and cycle-averaged behavior at k_* = 0.4.
  4. C4 (dynamics, merging point): exact per-momentum evolution of S_ell(t) - S_m(ell)
     vs u = D t / ell^2 for ell in {16, 32, 64, 128}, avoiding finite-ring aliasing
     revivals and verifying O(1/ell) collapse convergence.
  5. C5 (dynamics, beyond merging point): exact exponential relaxation for q in
     {0.1, 0.2, 0.3} (L=4096, ell=32, plus ell-check), comparing flux (theta=pi/2,
     rate 4 D q^2) vs no-flux (theta=0, rate 2 D q^2 with 2 eps_0 oscillations),
     alongside ||delta C_A(t)||_F and global state infidelity per cell (rate 4 D q^2
     in both cases).

Outputs:
  data/figS6/results.npz   (numerical arrays for plotting)
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from scipy import linalg

OUT_DIR = Path(__file__).resolve().parent
DATA_DIR = OUT_DIR.parent / "data" / "figS6"


# =============================================================================
# Core Bloch, steady-state, momentum-space, and real-space utilities
# =============================================================================


def h_vn(nu: np.ndarray) -> np.ndarray:
    """Binary von Neumann entropy h(nu) = -nu ln nu - (1-nu) ln(1-nu)."""
    nu = np.asarray(nu, dtype=float)
    out = np.zeros_like(nu)
    mask = (nu > 0.0) & (nu < 1.0)
    nm = nu[mask]
    out[mask] = -nm * np.log(nm) - (1.0 - nm) * np.log1p(-nm)
    return out


def model_params(
    r0: float = 0.5,
    theta: float = np.pi / 2.0,
    J: float = 1.0,
    Omega: float = 1.0,
    eta: float = 0.5,
    kappa: float | None = None,
) -> dict[str, float]:
    """Compute consistent model parameters on the annihilation path (or custom theta/kappa).

    By default, kappa = 2 |t_0| r_0 so the overlap at k=0 is r_0.
    For theta=pi/2, Omega=1, eta=0.5: |t_0| = sqrt(5)/2, kappa = sqrt(5)*r_0.
    For theta=0,    Omega=1, eta=0.5: |t_0| = 3/2,       kappa = 3*r_0.
    """
    t0 = Omega * (1.0 + eta * np.exp(1j * theta))
    abs_t0 = float(np.abs(t0))
    if kappa is None:
        kappa = 2.0 * abs_t0 * r0
    else:
        r0 = kappa / (2.0 * abs_t0)
    eps0_sq = abs_t0**2 - 0.25 * kappa**2
    if eps0_sq <= 0.0:
        raise ValueError(f"Not on annihilation side (eps0^2 = {eps0_sq} <= 0)")
    eps0 = float(np.sqrt(eps0_sq))
    T0 = 1.0 - r0**2
    D = kappa * J / (4.0 * eps0)
    return {
        "J": float(J),
        "Omega": float(Omega),
        "eta": float(eta),
        "theta": float(theta),
        "kappa": float(kappa),
        "abs_t0": abs_t0,
        "r0": float(r0),
        "T0": float(T0),
        "eps0": eps0,
        "D": float(D),
    }


def bloch_quantities(
    ks: np.ndarray,
    Delta: float,
    kappa: float,
    theta: float = np.pi / 2.0,
    J: float = 1.0,
    Omega: float = 1.0,
    eta: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute d_k, t_k, and lambda_k with Im(lambda_k) >= 0 (Re >= 0 when Im == 0)."""
    omega_k = -2.0 * J * np.cos(ks)
    tk = Omega * (1.0 + eta * np.exp(1j * (theta - ks)))
    dk = 0.5 * (omega_k - Delta + 1j * kappa)
    lam = np.sqrt(dk * dk + np.abs(tk) ** 2)
    flip = (np.imag(lam) < 0.0) | ((np.imag(lam) == 0.0) & (np.real(lam) < 0.0))
    lam = np.where(flip, -lam, lam)
    return dk, tk, lam


def find_complex_eps(
    Delta: float,
    kappa: float,
    theta: float = np.pi / 2.0,
    J: float = 1.0,
    Omega: float = 1.0,
    eta: float = 0.5,
) -> np.ndarray:
    """Find all 4 complex momenta k_EP (Re(k) in [-pi, pi)) solving lambda_k^2 = 0.

    Writing z = e^{i k}, lambda_k^2 is a Laurent polynomial from z^{-2} to z^{+2};
    multiplying by z^2 yields a quartic polynomial whose roots give k_EP = -i ln z.
    """
    a = 0.5 * (-Delta + 1j * kappa)
    c_p2 = 0.25 * J**2
    c_p1 = -J * a + Omega**2 * eta * np.exp(-1j * theta)
    c_0 = 0.5 * J**2 + a**2 + Omega**2 * (1.0 + eta**2)
    c_m1 = -J * a + Omega**2 * eta * np.exp(1j * theta)
    c_m2 = 0.25 * J**2
    z_roots = np.roots([c_p2, c_p1, c_0, c_m1, c_m2])
    k_roots = -1j * np.log(z_roots)
    re_k = (np.real(k_roots) + np.pi) % (2.0 * np.pi) - np.pi
    k_roots = re_k + 1j * np.imag(k_roots)
    order = np.argsort(np.abs(np.imag(k_roots)))
    return k_roots[order]


def steady_state_blocks_inf(
    n_max: int,
    Delta: float,
    kappa: float,
    theta: float = np.pi / 2.0,
    J: float = 1.0,
    Omega: float = 1.0,
    eta: float = 0.5,
    n_grid: int = 65536,
) -> np.ndarray:
    """Compute steady-state 2x2 correlation blocks C(n) for n = 0..n_max via FFT
    on a twisted uniform grid k_m = 2*pi*(m + 1/2)/N (spectral accuracy for analytic P(k)).
    """
    ms = np.arange(n_grid)
    ks = 2.0 * np.pi * (ms + 0.5) / n_grid
    dk, tk, lam = bloch_quantities(ks, Delta, kappa, theta, J, Omega, eta)
    u1 = tk
    u2 = lam - dk
    nrm = np.sqrt(np.abs(u1) ** 2 + np.abs(u2) ** 2)
    u1 /= nrm
    u2 /= nrm

    Pk = np.empty((n_grid, 2, 2), dtype=complex)
    Pk[:, 0, 0] = np.abs(u1) ** 2
    Pk[:, 0, 1] = u1 * np.conj(u2)
    Pk[:, 1, 0] = u2 * np.conj(u1)
    Pk[:, 1, 1] = np.abs(u2) ** 2

    ns = np.arange(n_max + 1)
    twist = np.exp(1j * np.pi * ns / n_grid)
    blocks = np.empty((n_max + 1, 2, 2), dtype=complex)
    for a in range(2):
        for b in range(2):
            blocks[:, a, b] = twist * np.fft.ifft(Pk[:, a, b])[: n_max + 1]
    return blocks


def steady_state_blocks_exact_2idp(
    n_max: int,
    kstar: float,
    kappa: float,
    theta: float = np.pi / 2.0,
    J: float = 1.0,
    Omega: float = 1.0,
    eta: float = 0.5,
    panels_per_rad: int = 100,
    gl_order: int = 16,
) -> np.ndarray:
    """Machine-precision steady-state 2x2 correlation blocks C(n) for n=0..n_max
    with two IDPs (Delta = -2 J cos k_*), using composite Gauss-Legendre quadrature
    split at the exact jump momenta k = -k_* and k = +k_*.
    """
    Delta = -2.0 * J * np.cos(kstar)
    intervals = [(-np.pi, -kstar), (-kstar, kstar), (kstar, np.pi)]
    nodes_ref, weights_ref = np.polynomial.legendre.leggauss(gl_order)

    ks_list = []
    ws_list = []
    for a, b in intervals:
        n_pan = max(8, int(np.ceil((b - a) * panels_per_rad)))
        edges = np.linspace(a, b, n_pan + 1)
        mids = 0.5 * (edges[:-1] + edges[1:])
        half = 0.5 * (edges[1:] - edges[:-1])
        ks_list.append((mids[:, None] + half[:, None] * nodes_ref[None, :]).ravel())
        ws_list.append((half[:, None] * weights_ref[None, :]).ravel())

    ks = np.concatenate(ks_list)
    ws = np.concatenate(ws_list) / (2.0 * np.pi)

    dk, tk, lam = bloch_quantities(ks, Delta, kappa, theta, J, Omega, eta)
    u1 = tk
    u2 = lam - dk
    nrm = np.sqrt(np.abs(u1) ** 2 + np.abs(u2) ** 2)
    u1 /= nrm
    u2 /= nrm

    Pk = np.empty((len(ks), 4), dtype=complex)
    Pk[:, 0] = np.abs(u1) ** 2 * ws
    Pk[:, 1] = u1 * np.conj(u2) * ws
    Pk[:, 2] = u2 * np.conj(u1) * ws
    Pk[:, 3] = np.abs(u2) ** 2 * ws

    ns = np.arange(n_max + 1)
    exp_mat = np.exp(1j * np.outer(ns, ks))
    res_flat = exp_mat @ Pk
    return res_flat.reshape((n_max + 1, 2, 2))


def build_toeplitz_CA(blocks: np.ndarray, ell: int) -> np.ndarray:
    """Build the 2*ell x 2*ell Hermitian block-Toeplitz correlation matrix C_A
    from blocks[n] = (C_A)_{j, j-n} for n = 0, ..., ell-1.
    """
    CA = np.empty((2 * ell, 2 * ell), dtype=complex)
    idx = np.arange(ell)
    diff = idx[:, None] - idx[None, :]
    pos = diff >= 0
    adiff = np.abs(diff)
    for a in range(2):
        for b in range(2):
            CA[a::2, b::2] = np.where(
                pos,
                blocks[adiff, a, b],
                np.conj(blocks[adiff, b, a]),
            )
    return CA


class MomentumRingSimulator:
    """Exact momentum-space normalized no-click evolution on an L-cell APBC ring.

    Initial state: all chain sites a_j filled (one fermion per cell), v_0 = (1, 0)^T
    at every twisted momentum k_m = 2*pi*(m + 1/2)/L.
    Uses stable factorization e^{-i M_k t} v_0 = e^{-i lam t}[Pi_+ v_0 + e^{2i lam t} Pi_- v_0]
    where |e^{2i lam t}| = e^{-2 Im(lam) t} <= 1 prevents overflow at arbitrarily large t.
    """

    def __init__(
        self,
        L: int,
        Delta: float,
        kappa: float,
        theta: float = np.pi / 2.0,
        J: float = 1.0,
        Omega: float = 1.0,
        eta: float = 0.5,
    ):
        self.L = int(L)
        self.Delta = float(Delta)
        self.kappa = float(kappa)
        self.theta = float(theta)
        self.J = float(J)
        self.Omega = float(Omega)
        self.eta = float(eta)

        ms = np.arange(self.L)
        self.ks = 2.0 * np.pi * (ms + 0.5) / self.L
        self.dk, self.tk, self.lam = bloch_quantities(
            self.ks, Delta, kappa, theta, J, Omega, eta
        )
        # Spectral projectors applied to v_0 = (1, 0)^T
        self.p_plus_1 = 0.5 * (1.0 + self.dk / self.lam)
        self.p_plus_2 = 0.5 * (np.conj(self.tk) / self.lam)
        self.p_minus_1 = 0.5 * (1.0 - self.dk / self.lam)
        self.p_minus_2 = -0.5 * (np.conj(self.tk) / self.lam)

        # Steady-state normalized occupied right eigenvector u_k^{(+)}
        u1 = self.tk.copy()
        u2 = self.lam - self.dk
        nrm = np.sqrt(np.abs(u1) ** 2 + np.abs(u2) ** 2)
        self.u1_inf = u1 / nrm
        self.u2_inf = u2 / nrm

    def state_at_t(self, t: float) -> tuple[np.ndarray, np.ndarray, float]:
        """Return normalized (u1(k,t), u2(k,t)) and ln p_0(t)."""
        if np.isinf(t):
            return self.u1_inf, self.u2_inf, float("nan")
        fac = np.exp(2j * self.lam * t)
        w1 = self.p_plus_1 + fac * self.p_minus_1
        w2 = self.p_plus_2 + fac * self.p_minus_2
        nrm2 = np.abs(w1) ** 2 + np.abs(w2) ** 2
        ln_p0 = float(np.sum(-(self.kappa - 2.0 * np.imag(self.lam)) * t + np.log(nrm2)))
        nrm = np.sqrt(nrm2)
        return w1 / nrm, w2 / nrm, ln_p0

    def blocks_at_t(self, t: float, ell_max: int) -> tuple[np.ndarray, float]:
        """Compute correlation blocks C(n; t) for n = 0..ell_max-1 and ln p_0(t)."""
        u1, u2, ln_p0 = self.state_at_t(t)
        ns = np.arange(ell_max)
        twist = np.exp(1j * np.pi * ns / self.L)
        blocks = np.empty((ell_max, 2, 2), dtype=complex)
        blocks[:, 0, 0] = twist * np.fft.ifft(np.abs(u1) ** 2)[:ell_max]
        blocks[:, 0, 1] = twist * np.fft.ifft(u1 * np.conj(u2))[:ell_max]
        blocks[:, 1, 0] = twist * np.fft.ifft(u2 * np.conj(u1))[:ell_max]
        blocks[:, 1, 1] = twist * np.fft.ifft(np.abs(u2) ** 2)[:ell_max]
        return blocks, ln_p0

    def infidelity_per_cell_at_t(self, t: float) -> float:
        """Compute -(1/L) ln |<Psi(t)|Psi(inf)>|^2 = -(1/L) sum_k ln |<u_k(t)|u_k(inf)>|^2."""
        u1, u2, _ = self.state_at_t(t)
        ov2 = np.abs(np.conj(self.u1_inf) * u1 + np.conj(self.u2_inf) * u2) ** 2
        return float(-np.mean(np.log(np.clip(ov2, 1e-300, 1.0))))

    def entropies_at_t(self, t: float, ells: list[int] | tuple[int, ...]) -> dict[int, float]:
        """Compute S_ell(t) for a list of block sizes ell at time t."""
        ell_max = max(ells)
        blocks, _ = self.blocks_at_t(t, ell_max)
        res = {}
        for ell in ells:
            CA = build_toeplitz_CA(blocks, ell)
            eigs = np.clip(linalg.eigvalsh(CA), 0.0, 1.0)
            res[int(ell)] = float(np.sum(h_vn(eigs)))
        return res


def realspace_H_eff(
    L: int,
    Delta: float,
    kappa: float,
    theta: float = np.pi / 2.0,
    J: float = 1.0,
    Omega: float = 1.0,
    eta: float = 0.5,
    apbc: bool = True,
) -> np.ndarray:
    """Build 2L x 2L real-space single-particle non-Hermitian H_eff on an L-cell ring.
    Basis ordering: (a_0, b_0, a_1, b_1, ..., a_{L-1}, b_{L-1}).
    """
    H = np.zeros((2 * L, 2 * L), dtype=complex)
    for j in range(L):
        aj, bj = 2 * j, 2 * j + 1
        H[bj, bj] = Delta - 1j * kappa
        H[aj, bj] = Omega
        H[bj, aj] = Omega
        jn = (j + 1) % L
        sign = -1.0 if (apbc and j == L - 1) else 1.0
        an = 2 * jn
        H[aj, an] += -J * sign
        H[an, aj] += -J * sign
        H[an, bj] += eta * Omega * np.exp(1j * theta) * sign
        H[bj, an] += eta * Omega * np.exp(-1j * theta) * sign
    return H


def realspace_noclick_entropies(
    L: int,
    ell: int,
    times: np.ndarray,
    Delta: float,
    kappa: float,
    theta: float = np.pi / 2.0,
    J: float = 1.0,
    Omega: float = 1.0,
    eta: float = 0.5,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Independent real-space check: evolve L occupied orbitals (all a_j filled)
    via expm(-i H_eff t) with QR re-orthonormalization, compute C(t) = U U^dagger
    and S_ell(t) for sorted `times`.
    """
    H = realspace_H_eff(L, Delta, kappa, theta, J, Omega, eta, apbc=True)
    U = np.zeros((2 * L, L), dtype=complex)
    for j in range(L):
        U[2 * j, j] = 1.0

    times = np.asarray(times, dtype=float)
    t_prev = 0.0
    S_out = np.empty(len(times), dtype=float)
    CA_list = []
    for idx, t in enumerate(times):
        dt = t - t_prev
        if dt > 0.0:
            n_sub = max(1, int(np.ceil(dt / 2.0)))
            sub_dt = dt / n_sub
            prop = linalg.expm(-1j * H * sub_dt)
            for _ in range(n_sub):
                U = prop @ U
                U, _ = linalg.qr(U, mode="economic")
            t_prev = t
        C = U @ U.conj().T
        CA = C[: 2 * ell, : 2 * ell]
        eigs = np.clip(linalg.eigvalsh(CA), 0.0, 1.0)
        S_out[idx] = float(np.sum(h_vn(eigs)))
        CA_list.append(CA)
    return S_out, CA_list


def ols_fit(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Ordinary least squares returning (beta, se_beta, rms_resid)."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = max(1, len(y) - X.shape[1])
    s2 = float(np.sum(resid**2) / dof)
    cov = s2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.maximum(0.0, np.diag(cov)))
    rms = float(np.sqrt(np.mean(resid**2)))
    return beta, se, rms


# =============================================================================
# Verification routines for cross-check and claims C1-C5
# =============================================================================


def run_crosscheck(p: dict[str, float]) -> dict:
    """0. Real-space expm(-i H_eff t) + QR vs momentum-space FFT simulator (L=64, ell=8)."""
    print("=== 0. Independent real-space vs momentum-space cross-check (L=64, ell=8) ===")
    L, ell = 64, 8
    ts = np.array([0.0, 0.5, 2.0, 5.0, 15.0, 40.0])
    p_nf = model_params(r0=0.5, theta=0.0)
    cases = [
        ("two_IDPs_kstar_0.3_flux", -2.0 * np.cos(0.3), p["kappa"], p["theta"]),
        ("merging_kstar_0_flux", -2.0, p["kappa"], p["theta"]),
        ("gapped_q_0.3_flux", -2.0 * np.cosh(0.3), p["kappa"], p["theta"]),
        ("gapped_q_0.3_noflux", -2.0 * np.cosh(0.3), p_nf["kappa"], p_nf["theta"]),
    ]
    out = {"L": L, "ell": ell, "times": ts.tolist(), "cases": {}}
    for name, Delta, kappa, theta in cases:
        S_rs, CA_rs = realspace_noclick_entropies(L, ell, ts, Delta, kappa, theta)
        sim = MomentumRingSimulator(L, Delta, kappa, theta)
        max_dS = 0.0
        max_dC = 0.0
        for i, t in enumerate(ts):
            bl, _ = sim.blocks_at_t(t, ell)
            CA_k = build_toeplitz_CA(bl, ell)
            S_k = sim.entropies_at_t(t, [ell])[ell]
            max_dS = max(max_dS, abs(S_rs[i] - S_k))
            max_dC = max(max_dC, float(linalg.norm(CA_rs[i] - CA_k)))
        print(f"  {name:25s}: max |dS| = {max_dS:.3e}, max ||dC_A||_F = {max_dC:.3e}")
        assert max_dS < 1e-12 and max_dC < 1e-12
        out["cases"][name] = {"max_abs_dS": max_dS, "max_fro_dC": max_dC}
    return out


def run_c1(p: dict[str, float]) -> tuple[dict, dict]:
    """C1: Steady-state 2x2 correlation blocks with two IDPs decay as 1/n with wave number k_*."""
    print("\n=== 1. C1: Steady-state correlations with two IDPs ===")
    kstars = [0.05, 0.2, 0.5, 1.0]
    n_max_plot = 400
    ns_plot = np.arange(1, n_max_plot + 1)
    summary = {"kstars": kstars, "n_max_plot": n_max_plot, "results": {}, "sm_k002_check": {}}
    arrays = {"c1_ns": ns_plot}

    for ks in kstars:
        # Use n_max = 800 for small k_*=0.05 so upper envelope covers >12 half-periods
        n_max = 800 if ks <= 0.06 else 400
        ns = np.arange(1, n_max + 1)
        Delta = -2.0 * np.cos(ks)
        blocks = steady_state_blocks_exact_2idp(
            n_max, ks, p["kappa"], p["theta"], panels_per_rad=100, gl_order=16
        )
        blocks_ref = steady_state_blocks_exact_2idp(
            n_max, ks, p["kappa"], p["theta"], panels_per_rad=140, gl_order=16
        )
        quad_err = float(np.max(np.linalg.norm(blocks - blocks_ref, axis=(1, 2))))
        norms = np.linalg.norm(blocks[1:], axis=(1, 2))

        # Exact two-jump leading asymptotic formula:
        # C_asym(n) = -(e^{i k_* n} dP_+ + e^{-i k_* n} dP_-) / (2*pi*i*n)
        eps = 1e-10
        ks_j = np.array([ks + eps, ks - eps, -ks + eps, -ks - eps])
        dk_j, tk_j, lam_j = bloch_quantities(ks_j, Delta, p["kappa"], p["theta"])
        u1_j, u2_j = tk_j.copy(), lam_j - dk_j
        nr_j = np.sqrt(np.abs(u1_j) ** 2 + np.abs(u2_j) ** 2)
        u1_j /= nr_j
        u2_j /= nr_j
        Ps = np.array(
            [
                [
                    [abs(u1_j[i]) ** 2, u1_j[i] * np.conj(u2_j[i])],
                    [u2_j[i] * np.conj(u1_j[i]), abs(u2_j[i]) ** 2],
                ]
                for i in range(4)
            ]
        )
        dP_plus = Ps[0] - Ps[1]
        dP_minus = Ps[2] - Ps[3]
        C_asym = -(
            np.exp(1j * ks * ns)[:, None, None] * dP_plus[None, :, :]
            + np.exp(-1j * ks * ns)[:, None, None] * dP_minus[None, :, :]
        ) / (2j * np.pi * ns[:, None, None])
        asym_norms = np.linalg.norm(C_asym, axis=(1, 2))
        pc_norms = np.sqrt(2.0 * p["T0"]) * np.abs(np.sin(ks * ns)) / (np.pi * ns)

        # Fit upper envelope (local maxima of ||C(n)||_F)
        n_min_env = 40
        idx_max = [
            i
            for i in range(n_min_env, n_max - 2)
            if norms[i] >= norms[i - 1] and norms[i] >= norms[i + 1]
        ]
        n_peaks = ns[idx_max]
        y_peaks = norms[idx_max]
        X = np.column_stack([np.ones_like(n_peaks, dtype=float), np.log(n_peaks)])
        beta, se, rms = ols_fit(X, np.log(y_peaks))
        slope, slope_se = float(beta[1]), float(se[1])

        # Dominant wave number from zero-padded Hann-windowed FFT of n * C_{01}(n)
        sl = slice(19, n_max)
        sig = ns[sl] * blocks[1:][sl, 0, 1]
        win = np.hanning(len(sig))
        n_fft = 65536
        spec = np.abs(np.fft.fft(sig * win, n=n_fft))
        freqs = 2.0 * np.pi * np.fft.fftfreq(n_fft, d=1.0)
        k_peak_pos = float(freqs[freqs > 0][np.argmax(spec[freqs > 0])])
        k_peak_neg = float(-freqs[freqs < 0][np.argmax(spec[freqs < 0])])

        rel_100 = float(linalg.norm(blocks[100] - C_asym[99]) / norms[99])
        rel_200 = float(linalg.norm(blocks[200] - C_asym[199]) / norms[199])
        rel_400 = float(linalg.norm(blocks[400] - C_asym[399]) / norms[399])
        r_plus = float(p["kappa"] / (2.0 * abs(tk_j[0])))
        r_minus = float(p["kappa"] / (2.0 * abs(tk_j[2])))

        print(
            f"  k*={ks:4.2f} (r+={r_plus:.3f}, r-={r_minus:.3f}): quad_err={quad_err:.1e}, "
            f"slope={slope:.4f}+/-{slope_se:.4f} ({len(n_peaks)} peaks, n in [{int(n_peaks[0])},{int(n_peaks[-1])}]), "
            f"k_FFT=(+{k_peak_pos:.4f}, -{k_peak_neg:.4f}), rel_err(400)={rel_400:.2e}"
        )
        key = f"kstar_{ks:.2f}"
        summary["results"][key] = {
            "kstar": ks,
            "n_max": n_max,
            "r_plus": r_plus,
            "r_minus": r_minus,
            "quad_err": quad_err,
            "n_peaks": int(len(n_peaks)),
            "fit_window": [int(n_peaks[0]), int(n_peaks[-1])],
            "envelope_slope": slope,
            "envelope_slope_se": slope_se,
            "k_fft_pos": k_peak_pos,
            "k_fft_neg": k_peak_neg,
            "rel_err_two_jump_n100": rel_100,
            "rel_err_two_jump_n200": rel_200,
            "rel_err_two_jump_n400": rel_400,
        }
        arrays[f"c1_norms_{key}"] = norms[:n_max_plot]
        arrays[f"c1_asym_{key}"] = asym_norms[:n_max_plot]
        arrays[f"c1_pc_{key}"] = pc_norms[:n_max_plot]
        arrays[f"c1_C01_{key}"] = blocks[1 : n_max_plot + 1, 0, 1]

    # Direct check at k*=0.02, n in [25, 1000]
    bl02 = steady_state_blocks_exact_2idp(1000, 0.02, p["kappa"], p["theta"], panels_per_rad=80, gl_order=16)
    ns02 = np.arange(25, 1001)
    n_norm02 = ns02 * np.linalg.norm(bl02[25:1001], axis=(1, 2))
    pc02 = np.sqrt(2.0 * p["T0"]) * np.abs(np.sin(0.02 * ns02)) / np.pi
    away = np.abs(np.sin(0.02 * ns02)) > 0.3
    near_zero = np.abs(np.sin(0.02 * ns02)) < 0.02
    max_diff_away = float(np.max(np.abs(n_norm02[away] - pc02[away])))
    floor_zero = float(np.min(n_norm02[near_zero]))
    print(f"  k*=0.02 check (n in [25,1000]): max diff away from zeros = {max_diff_away:.2e}, floor at zeros = {floor_zero:.2e}")
    summary["sm_k002_check"] = {
        "kstar": 0.02,
        "n_window": [25, 1000],
        "max_diff_away_from_zeros": max_diff_away,
        "floor_at_zeros": floor_zero,
    }
    return summary, arrays


def run_c2(p: dict[str, float]) -> tuple[dict, dict]:
    """C2: Steady-state correlations at merging point (q=0) and beyond (q>0) decay
    exponentially as n^{-3/2} e^{-n/xi_EP(q)} with finite xi_EP(0) as q -> 0.
    """
    print("\n=== 2. C2: Steady-state correlations at merging point & gapped side ===")
    qs = [0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 1.0]
    n_max = 65
    ns = np.arange(1, n_max + 1)
    summary = {"qs": qs, "n_max": n_max, "results": {}}
    arrays = {"c2_ns": ns}

    q_fine = np.linspace(0.0, 1.05, 211)
    xi_ep_fine = np.array(
        [
            1.0 / abs(np.imag(find_complex_eps(-2.0 * np.cosh(qv), p["kappa"], p["theta"])[0]))
            for qv in q_fine
        ]
    )
    arrays["c2_q_fine"] = q_fine
    arrays["c2_xi_ep_fine"] = xi_ep_fine

    for q in qs:
        Delta = -2.0 * np.cosh(q)
        k_ep = find_complex_eps(Delta, p["kappa"], p["theta"])[0]
        im_kep = float(abs(np.imag(k_ep)))
        xi_ep = 1.0 / im_kep

        blocks = steady_state_blocks_inf(n_max, Delta, p["kappa"], p["theta"], n_grid=32768)
        blocks_ref = steady_state_blocks_inf(n_max, Delta, p["kappa"], p["theta"], n_grid=65536)
        grid_err = float(np.max(np.linalg.norm(blocks - blocks_ref, axis=(1, 2))))
        norms = np.linalg.norm(blocks[1:], axis=(1, 2))

        # Local decay rate of n^{3/2} ||P_n||_F between n=20 and n=40
        local_rate_20_40 = float(
            -np.log(((40.0**1.5) * norms[39]) / ((20.0**1.5) * norms[19])) / 20.0
        ) if norms[39] > 1e-13 else float("nan")

        # Fit window: n >= 15 and norms > 1e-11 (well above 1e-15 floor)
        mask = (ns >= 15) & (norms > 1e-11)
        nf = ns[mask].astype(float)
        yf = norms[mask]

        # Fit 1: Fixed branch-point prefactor n^{-3/2} e^{-n/xi}
        X1 = np.column_stack([np.ones_like(nf), -nf])
        b1, se1, rms1 = ols_fit(X1, np.log((nf**1.5) * yf))
        inv_xi1, inv_xi1_se = float(b1[1]), float(se1[1])
        xi1 = 1.0 / inv_xi1
        xi1_se = inv_xi1_se / (inv_xi1**2)

        # Fit 2: Free power + exponential: log||C|| = c - alpha log n - n/xi
        X2 = np.column_stack([np.ones_like(nf), -np.log(nf), -nf])
        b2, se2, rms2 = ols_fit(X2, np.log(yf))
        alpha_free, alpha_se = float(b2[1]), float(se2[1])
        inv_xi2, inv_xi2_se = float(b2[2]), float(se2[2])
        xi2 = 1.0 / inv_xi2
        xi2_se = inv_xi2_se / (inv_xi2**2)

        # Fit 3: Pure exponential log||C|| = c - n/xi_pure (for reference)
        b3, _, _ = ols_fit(X1, np.log(yf))
        xi_pure = 1.0 / float(b3[1])

        print(
            f"  q={q:4.2f}: exact xi_EP={xi_ep:.5f} (|Im k_EP|={im_kep:.5f}, local_20_40={local_rate_20_40:.4f}) | "
            f"win n=[{int(nf[0])},{int(nf[-1])}] | "
            f"xi(n^-3/2)={xi1:.5f}+/-{xi1_se:.5f} | "
            f"free: alpha={alpha_free:.3f}+/-{alpha_se:.3f}, xi={xi2:.5f}+/-{xi2_se:.5f}"
        )
        key = f"q_{q:.2f}"
        summary["results"][key] = {
            "q": q,
            "k_ep_re": float(np.real(k_ep)),
            "k_ep_im": float(np.imag(k_ep)),
            "abs_k_ep": float(np.abs(k_ep)),
            "xi_ep_exact": xi_ep,
            "local_rate_20_40": local_rate_20_40,
            "grid_err": grid_err,
            "fit_window": [int(nf[0]), int(nf[-1])],
            "xi_fixed_3half": xi1,
            "xi_fixed_3half_se": xi1_se,
            "rms_fixed_3half": rms1,
            "alpha_free": alpha_free,
            "alpha_free_se": alpha_se,
            "xi_free": xi2,
            "xi_free_se": xi2_se,
            "xi_pure_exp": xi_pure,
        }
        arrays[f"c2_norms_{key}"] = norms
    return summary, arrays


def run_c3(p: dict[str, float]) -> tuple[dict, dict]:
    """C3: Dynamics with two IDPs: algebraic approach S_ell(t) - S_ell(inf) ~ c*ell/(2*D*k_* t),
    independent of ring size L once L >> max(v_g t, 8*pi*D*k_* t).
    """
    print("\n=== 3. C3: Dynamics with two IDPs (algebraic relaxation & L-independence) ===")
    D = p["D"]
    kstars = [0.1, 0.2, 0.4]
    ells = [16, 32, 64, 128]
    L_main = 65536
    taus = np.geomspace(0.25, 20.0, 28)

    summary = {
        "L_main": L_main,
        "kstars": kstars,
        "ells": ells,
        "results": {},
        "k04_cycle_avg": {},
        "k04_t8192_check": {},
        "L_check": {},
    }
    arrays = {"c3_taus": taus}

    # Part A: Scaling collapse & power-law fits across (k_*, ell)
    for ks in kstars:
        Delta = -2.0 * np.cos(ks)
        sim = MomentumRingSimulator(L_main, Delta, p["kappa"], p["theta"])
        S_inf = sim.entropies_at_t(np.inf, ells)
        for ell in ells:
            valid_mask = (8.0 * np.pi * taus * ell / L_main) <= 0.35
            dS_arr = np.full_like(taus, np.nan)
            for idx, tau in enumerate(taus):
                if not valid_mask[idx]:
                    continue
                t = tau * ell / (D * ks)
                St = sim.entropies_at_t(t, [ell])[ell]
                dS_arr[idx] = St - S_inf[ell]

            fit_mask = valid_mask & (taus >= 1.0) & (taus <= 12.0) & (dS_arr > 0)
            tf = taus[fit_mask]
            yf = dS_arr[fit_mask]
            X = np.column_stack([np.ones_like(tf), np.log(tf)])
            beta, se, rms = ols_fit(X, np.log(yf))
            slope, slope_se = float(beta[1]), float(se[1])
            prod = tf * yf
            prod_mean = float(np.mean(prod))
            prod_std = float(np.std(prod))

            key = f"kstar_{ks:.1f}_ell_{ell}"
            print(
                f"  k*={ks:.1f}, ell={ell:3d}: win tau=[{tf[0]:.2f},{tf[-1]:.2f}] ({len(tf)} pts), "
                f"slope={slope:.4f}+/-{slope_se:.4f}, mean(tau*dS)={prod_mean:.4f}+/-{prod_std:.4f} "
                f"(c_SM={2*prod_mean:.4f})"
            )
            summary["results"][key] = {
                "kstar": ks,
                "ell": ell,
                "S_inf": S_inf[ell],
                "fit_window_tau": [float(tf[0]), float(tf[-1])],
                "n_fit": int(len(tf)),
                "slope": slope,
                "slope_se": slope_se,
                "rms_log": rms,
                "prefac_at_tau1": float(np.exp(beta[0])),
                "mean_tau_dS": prod_mean,
                "std_tau_dS": prod_std,
                "c_SM_equiv": 2.0 * prod_mean,
            }
            arrays[f"c3_dS_{key}"] = dS_arr

        # For k*=0.4, also compute short-window cycle-averaged dS (over dt in [-3.5, 3.5], 15 pts)
        # to separate physical O(1/t) oscillations at 2*eps_+- from the smooth 1/t decay.
        if abs(ks - 0.4) < 1e-9:
            print("  [k*=0.4 cycle-averaged check (dt in [-3.5, +3.5], 15 pts per tau)]:")
            dt_offsets = np.linspace(-3.5, 3.5, 15)
            for ell in [32, 128]:
                valid_mask = (8.0 * np.pi * taus * ell / L_main) <= 0.35
                dS_avg = np.full_like(taus, np.nan)
                for idx, tau in enumerate(taus):
                    if not valid_mask[idx]:
                        continue
                    t0 = tau * ell / (D * ks)
                    vals = [sim.entropies_at_t(t0 + dt, [ell])[ell] - S_inf[ell] for dt in dt_offsets]
                    dS_avg[idx] = float(np.mean(vals))
                fit_mask = valid_mask & (taus >= 1.0) & (taus <= 12.0) & (dS_avg > 0)
                tf, yf = taus[fit_mask], dS_avg[fit_mask]
                X = np.column_stack([np.ones_like(tf), np.log(tf)])
                beta, se, rms = ols_fit(X, np.log(yf))
                prod = tf * yf
                print(
                    f"    k*=0.4 avg, ell={ell:3d}: slope={beta[1]:.4f}+/-{se[1]:.4f} "
                    f"(rms_log={rms:.4f}), mean(tau*dS)={np.mean(prod):.4f}+/-{np.std(prod):.4f} "
                    f"(c_SM={2*np.mean(prod):.4f})"
                )
                summary["k04_cycle_avg"][f"ell_{ell}"] = {
                    "ell": ell,
                    "fit_window_tau": [float(tf[0]), float(tf[-1])],
                    "slope": float(beta[1]),
                    "slope_se": float(se[1]),
                    "rms_log": rms,
                    "mean_tau_dS": float(np.mean(prod)),
                    "std_tau_dS": float(np.std(prod)),
                    "c_SM_equiv": float(2.0 * np.mean(prod)),
                }
                arrays[f"c3_dS_kstar_0.4_avg_ell_{ell}"] = dS_avg

            # Also check late-time behavior at t ~ 8192/J
            ts_late = np.linspace(8180.0, 8200.0, 41)
            for ell in [32, 128]:
                cs_late = np.array(
                    [(sim.entropies_at_t(tv, [ell])[ell] - S_inf[ell]) * (2.0 * D * ks * tv) / ell for tv in ts_late]
                )
                c_exact_8192 = float(
                    (sim.entropies_at_t(8192.0, [ell])[ell] - S_inf[ell]) * (2.0 * D * ks * 8192.0) / ell
                )
                print(
                    f"    k*=0.4 at t in [8180,8200], ell={ell:3d}: c in [{cs_late.min():.4f}, {cs_late.max():.4f}], "
                    f"mean={cs_late.mean():.4f}, at t=8192 exact: {c_exact_8192:.4f}"
                )
                summary["k04_t8192_check"][f"ell_{ell}"] = {
                    "c_min": float(cs_late.min()),
                    "c_max": float(cs_late.max()),
                    "c_mean": float(cs_late.mean()),
                    "c_at_8192": c_exact_8192,
                }

    # Part B: Explicit L-independence check at k*=0.2, ell=32 across L = 1024..65536
    ks_L, ell_L = 0.2, 32
    Delta_L = -2.0 * np.cos(ks_L)
    Ls_check = [1024, 2048, 4096, 8192, 16384, 32768, 65536]
    taus_L = np.geomspace(0.25, 16.0, 25)
    arrays["c3_Lcheck_Ls"] = np.array(Ls_check)
    arrays["c3_Lcheck_taus"] = taus_L
    print(f"\n  L-independence check (k*={ks_L}, ell={ell_L}):")
    dS_by_L = {}
    for L in Ls_check:
        sim = MomentumRingSimulator(L, Delta_L, p["kappa"], p["theta"])
        S_inf_L = sim.entropies_at_t(np.inf, [ell_L])[ell_L]
        vals = np.array(
            [sim.entropies_at_t(tau * ell_L / (D * ks_L), [ell_L])[ell_L] - S_inf_L for tau in taus_L]
        )
        dS_by_L[L] = vals
        arrays[f"c3_Lcheck_dS_L{L}"] = vals

    ref = dS_by_L[65536]
    for L in Ls_check:
        m1 = taus_L <= 1.0
        m2 = taus_L <= 2.0
        m5 = taus_L <= 5.0
        rel_tau1 = float(np.max(np.abs(dS_by_L[L][m1] - ref[m1]) / np.abs(ref[m1])))
        rel_tau2 = float(np.max(np.abs(dS_by_L[L][m2] - ref[m2]) / np.abs(ref[m2])))
        rel_tau5 = float(np.max(np.abs(dS_by_L[L][m5] - ref[m5]) / np.abs(ref[m5])))
        print(
            f"    L={L:5d}: max rel diff vs L=65536: tau<=1: {rel_tau1:.3e}, "
            f"tau<=2: {rel_tau2:.3e}, tau<=5: {rel_tau5:.3e}"
        )
        summary["L_check"][str(L)] = {
            "max_rel_diff_tau_le_1": rel_tau1,
            "max_rel_diff_tau_le_2": rel_tau2,
            "max_rel_diff_tau_le_5": rel_tau5,
        }
    return summary, arrays


def run_c4(p: dict[str, float]) -> tuple[dict, dict]:
    """C4: Dynamics at the merging point Delta=-2J: collapse of S_ell(t)-S_m(ell) vs u = D*t/ell^2."""
    print("\n=== 4. C4: Dynamics at the merging point (Delta = -2J) ===")
    D = p["D"]
    ells = [16, 32, 64, 128]
    us = np.geomspace(0.1, 64.0, 29)
    summary = {"ells": ells, "us_range": [float(us[0]), float(us[-1])], "results": {}}
    arrays = {"c4_us": us}

    # Precompute simulators on a pool of incommensurate large rings to avoid finite-ring
    # aliasing revivals (m * v_g * t mod L ~ 0) at large u*ell^2/D (up to t ~ 3.6e6).
    # For each (ell, u) we evaluate the 3 best-spaced L values and take their median,
    # also tracking the max spread between the closest two as a direct finite-L error bound.
    v_group = 1.0 / p["eps0"]  # 2 * d(Re lam)/dk at k=0 for theta=pi/2, A_1=1
    L_pool_small = [65536, 75000, 89000, 103000]
    L_pool_large = [131072, 150000, 179000, 211000, 262144]
    all_Ls = sorted(set(L_pool_small + L_pool_large))
    sims_pool = {Lc: MomentumRingSimulator(Lc, -2.0, p["kappa"], p["theta"]) for Lc in all_Ls}
    S_inf_pool = {Lc: sim.entropies_at_t(np.inf, ells) for Lc, sim in sims_pool.items()}

    def revival_margin(Lc: int, t: float) -> float:
        return min(
            min((m * v_group * t) % Lc, Lc - ((m * v_group * t) % Lc)) / Lc
            for m in range(1, 9)
        )

    dS_map = {}
    for ell in ells:
        L_pool = L_pool_small if ell <= 64 else L_pool_large
        dS = np.empty(len(us))
        max_L_spread = 0.0
        for iu, u in enumerate(us):
            t = u * (ell**2) / D
            ranked = sorted(L_pool, key=lambda Lc: revival_margin(Lc, t), reverse=True)[:3]
            vals = sorted(
                sims_pool[Lc].entropies_at_t(t, [ell])[ell] - S_inf_pool[Lc][ell] for Lc in ranked
            )
            # Median of the 3 top-margin rings; verify closest pair agrees tightly
            dS[iu] = vals[1]
            pair_spread = min(abs(vals[1] - vals[0]), abs(vals[2] - vals[1])) / abs(vals[1])
            max_L_spread = max(max_L_spread, pair_spread)

        S_inf = S_inf_pool[L_pool[0]][ell]
        dS_map[ell] = dS
        arrays[f"c4_dS_ell_{ell}"] = dS

        # Power-law fit on u in [4, 64]
        mask = (us >= 4.0 - 1e-9) & (us <= 64.0 + 1e-9)
        uf, yf = us[mask], dS[mask]
        X = np.column_stack([np.ones_like(uf), np.log(uf)])
        beta, se, rms = ols_fit(X, np.log(yf))

        # Analytic-motivated form: dS(u) = (a * ln(u) + b) / sqrt(u) on u in [4, 64]
        X_log = np.column_stack([np.log(uf) / np.sqrt(uf), 1.0 / np.sqrt(uf)])
        b_log, _, _ = ols_fit(X_log, yf)
        rel_rms_log = float(np.sqrt(np.mean(((yf - X_log @ b_log) / yf) ** 2)))

        print(
            f"  ell={ell:3d}: S_inf={S_inf:.6f}, max_L_spread={max_L_spread:.2e} | "
            f"power-law u in [4,64]: slope={beta[1]:.4f}+/-{se[1]:.4f} (rms_log={rms:.4f}) | "
            f"(a ln u + b)/sqrt(u): a={b_log[0]:.4f}, b={b_log[1]:.4f} (rel_rms={rel_rms_log:.4%})"
        )
        summary["results"][f"ell_{ell}"] = {
            "ell": ell,
            "L_pool": L_pool,
            "max_L_rel_spread": max_L_spread,
            "S_inf": S_inf,
            "fit_window_u": [float(uf[0]), float(uf[-1])],
            "power_slope": float(beta[1]),
            "power_slope_se": float(se[1]),
            "power_rms_log": rms,
            "log_over_sqrt_a": float(b_log[0]),
            "log_over_sqrt_b": float(b_log[1]),
            "log_over_sqrt_rel_rms": rel_rms_log,
        }

    # Quantify collapse quality relative to ell=128 on u in [0.1, 64] and [0.25, 64]
    m_col = us >= 0.25 - 1e-9
    ref = dS_map[128][m_col]
    collapse_stats = {}
    for ell in [16, 32, 64]:
        rel = np.abs(dS_map[ell][m_col] - ref) / ref
        collapse_stats[f"ell_{ell}_vs_128"] = {
            "max_rel_diff": float(np.max(rel)),
            "rms_rel_diff": float(np.sqrt(np.mean(rel**2))),
        }
        print(
            f"  Collapse ell={ell:2d} vs ell=128 on u in [0.25,64]: "
            f"max rel diff = {np.max(rel):.2%}, rms = {np.sqrt(np.mean(rel**2)):.2%}"
        )
    summary["collapse"] = collapse_stats
    return summary, arrays


def run_c5(p: dict[str, float]) -> tuple[dict, dict]:
    """C5: Dynamics beyond merging point (q > 0): exponential approach with rate 4*D*q^2
    with flux (theta=pi/2) vs 2*D*q^2 with 2*eps_0 oscillations without flux (theta=0),
    plus ||delta C_A||_F and global state infidelity per cell.
    """
    print("\n=== 5. C5: Dynamics beyond the merging point (gapped side, flux vs no-flux) ===")
    L = 4096
    ell = 32
    qs = [0.1, 0.2, 0.3]
    p_flux = p  # theta=pi/2, r0=0.5, D=1/(2*sqrt(3))
    p_noflux = model_params(r0=0.5, theta=0.0)  # theta=0, kappa=1.5, same r0=0.5 & D

    summary = {
        "L": L,
        "ell": ell,
        "qs": qs,
        "params_flux": p_flux,
        "params_noflux": p_noflux,
        "flux": {},
        "noflux": {},
        "noflux_same_kappa": {},
        "ell_check_flux_q02": {},
    }
    arrays = {}

    # --- A. With flux (theta = pi/2) ---
    print("  [A] With flux (theta=pi/2, r0=0.5, D=0.28868):")
    for q in qs:
        Delta = -2.0 * np.cosh(q)
        D = p_flux["D"]
        rate4 = 4.0 * D * q**2
        ks_d = np.linspace(-np.pi, np.pi, 200001)
        _, _, lam_d = bloch_quantities(ks_d, Delta, p_flux["kappa"], p_flux["theta"])
        exact_gap = float(np.min(2.0 * np.imag(lam_d)))

        sim = MomentumRingSimulator(L, Delta, p_flux["kappa"], p_flux["theta"])
        S_inf = sim.entropies_at_t(np.inf, [ell])[ell]
        bl_inf, _ = sim.blocks_at_t(np.inf, ell)
        CA_inf = build_toeplitz_CA(bl_inf, ell)

        t_max = min(18.0 / rate4, 2000.0)
        ts = np.linspace(0.5 / rate4, t_max, 45)
        dS = np.empty(len(ts))
        dC = np.empty(len(ts))
        infid = np.empty(len(ts))
        for i, t in enumerate(ts):
            bl_t, _ = sim.blocks_at_t(t, ell)
            CA_t = build_toeplitz_CA(bl_t, ell)
            eigs = np.clip(linalg.eigvalsh(CA_t), 0.0, 1.0)
            dS[i] = float(np.sum(h_vn(eigs))) - S_inf
            dC[i] = float(linalg.norm(CA_t - CA_inf))
            infid[i] = sim.infidelity_per_cell_at_t(t)

        fmask = (rate4 * ts >= 5.0) & (dS > 1e-10)
        tf, yS, yC, yI = ts[fmask], dS[fmask], dC[fmask], infid[fmask]

        X1 = np.column_stack([np.ones_like(tf), -tf])
        bS1, seS1, _ = ols_fit(X1, np.log(yS))
        X2 = np.column_stack([np.ones_like(tf), np.log(tf), -tf])
        bS2, seS2, _ = ols_fit(X2, np.log(yS))
        bC2, seC2, _ = ols_fit(X2, np.log(yC))
        bI2, seI2, _ = ols_fit(X2, np.log(yI))

        sim_ref = MomentumRingSimulator(8192, Delta, p_flux["kappa"], p_flux["theta"])
        dS_ref_end = sim_ref.entropies_at_t(tf[-1], [ell])[ell] - sim_ref.entropies_at_t(np.inf, [ell])[ell]
        rel_L_err = abs(yS[-1] - dS_ref_end) / abs(dS_ref_end)

        print(
            f"    q={q:.1f}: 4Dq^2={rate4:.6f} (2*exact_gap={2*exact_gap:.6f}) | "
            f"win t=[{tf[0]:.0f},{tf[-1]:.0f}] | "
            f"pure_exp={bS1[1]/(D*q**2):.4f}+/-{seS1[1]/(D*q**2):.4f} | "
            f"t^a*exp: dS={bS2[2]/(D*q**2):.4f}+/-{seS2[2]/(D*q**2):.4f} (a={bS2[1]:+.3f}), "
            f"||dC||={bC2[2]/(D*q**2):.4f}, infid={bI2[2]/(D*q**2):.4f} (a={bI2[1]:+.3f}) | L_err={rel_L_err:.1e}"
        )
        key = f"q_{q:.1f}"
        summary["flux"][key] = {
            "q": q,
            "rate_4Dq2": rate4,
            "exact_gap": exact_gap,
            "fit_window_t": [float(tf[0]), float(tf[-1])],
            "n_fit": int(len(tf)),
            "pure_exp_rate": float(bS1[1]),
            "pure_exp_rate_se": float(seS1[1]),
            "pure_exp_ratio_Dq2": float(bS1[1] / (D * q**2)),
            "prefac_fit_rate": float(bS2[2]),
            "prefac_fit_rate_se": float(seS2[2]),
            "prefac_fit_ratio_Dq2": float(bS2[2] / (D * q**2)),
            "prefac_fit_alpha": float(bS2[1]),
            "dC_fit_ratio_Dq2": float(bC2[2] / (D * q**2)),
            "dC_fit_alpha": float(bC2[1]),
            "infid_fit_ratio_Dq2": float(bI2[2] / (D * q**2)),
            "infid_fit_alpha": float(bI2[1]),
            "L_rel_err_at_tend": float(rel_L_err),
        }
        arrays[f"c5_flux_t_{key}"] = ts
        arrays[f"c5_flux_dS_{key}"] = dS
        arrays[f"c5_flux_dC_{key}"] = dC

    # ell-independence check at q=0.2 with flux
    q_chk = 0.2
    Delta_chk = -2.0 * np.cosh(q_chk)
    sim_chk = MomentumRingSimulator(L, Delta_chk, p_flux["kappa"], p_flux["theta"])
    ts_chk = np.linspace(150.0, 420.0, 20)
    X2_chk = np.column_stack([np.ones_like(ts_chk), np.log(ts_chk), -ts_chk])
    for ell_c in [16, 32, 64]:
        S_inf_c = sim_chk.entropies_at_t(np.inf, [ell_c])[ell_c]
        y_c = np.array([sim_chk.entropies_at_t(t, [ell_c])[ell_c] - S_inf_c for t in ts_chk])
        b_c, se_c, _ = ols_fit(X2_chk, np.log(y_c))
        ratio_c = float(b_c[2] / (p_flux["D"] * q_chk**2))
        print(f"    ell-check (flux, q=0.2, ell={ell_c:2d}, t in [150,420]): gamma/(Dq^2)={ratio_c:.4f}, alpha={b_c[1]:+.3f}")
        summary["ell_check_flux_q02"][f"ell_{ell_c}"] = {
            "gamma_over_Dq2": ratio_c,
            "gamma_over_Dq2_se": float(se_c[2] / (p_flux["D"] * q_chk**2)),
            "alpha": float(b_c[1]),
        }

    # --- B. Without flux (theta = 0, kappa = 1.5 -> same r0=0.5 & D) ---
    print("  [B] Without flux (theta=0, kappa=1.5, r0=0.5, D=0.28868, 2*eps0=2.5981):")
    period_est = np.pi / p_noflux["eps0"]
    for q in qs:
        Delta = -2.0 * np.cosh(q)
        D = p_noflux["D"]
        rate2 = 2.0 * D * q**2
        ks_d = np.linspace(-np.pi, np.pi, 200001)
        _, _, lam_d = bloch_quantities(ks_d, Delta, p_noflux["kappa"], p_noflux["theta"])
        exact_gap = float(np.min(2.0 * np.imag(lam_d)))

        sim = MomentumRingSimulator(L, Delta, p_noflux["kappa"], p_noflux["theta"])
        S_inf = sim.entropies_at_t(np.inf, [ell])[ell]
        bl_inf, _ = sim.blocks_at_t(np.inf, ell)
        CA_inf = build_toeplitz_CA(bl_inf, ell)

        t_centers = np.linspace(max(120.0, 2.5 / rate2), min(14.0 / rate2, 2200.0), 18)
        env_amp = np.empty(len(t_centers))
        dC_env = np.empty(len(t_centers))
        infid_c = np.empty(len(t_centers))
        mid_idx = len(t_centers) // 2
        fine_t = None
        fine_dS = None
        for i, tc in enumerate(t_centers):
            tw = np.linspace(tc - period_est, tc + period_est, 41)
            vals = np.array([sim.entropies_at_t(tv, [ell])[ell] - S_inf for tv in tw])
            env_amp[i] = 0.5 * (float(np.max(vals)) - float(np.min(vals)))
            bl_c, _ = sim.blocks_at_t(tc, ell)
            dC_env[i] = float(linalg.norm(build_toeplitz_CA(bl_c, ell) - CA_inf))
            infid_c[i] = sim.infidelity_per_cell_at_t(tc)
            if i == mid_idx:
                fine_t = np.linspace(tc, tc + 6.0 * period_est, 241)
                fine_dS = np.array([sim.entropies_at_t(tv, [ell])[ell] - S_inf for tv in fine_t])

        dt_fine = fine_t[1] - fine_t[0]
        sig_det = fine_dS * np.exp(rate2 * (fine_t - fine_t[0]))
        sig_det -= np.mean(sig_det)
        win = np.hanning(len(sig_det))
        n_fft = 65536
        spec = np.abs(np.fft.rfft(sig_det * win, n=n_fft))
        omegas = 2.0 * np.pi * np.fft.rfftfreq(n_fft, d=dt_fine)
        omega_fit = float(omegas[np.argmax(spec)])

        fmask = (rate2 * t_centers >= 5.0) & (env_amp > 1e-10)
        tf, yf = t_centers[fmask], env_amp[fmask]
        X1 = np.column_stack([np.ones_like(tf), -tf])
        b1, se1, _ = ols_fit(X1, np.log(yf))
        X2 = np.column_stack([np.ones_like(tf), np.log(tf), -tf])
        b2, se2, _ = ols_fit(X2, np.log(yf))
        bC2, _, _ = ols_fit(X2, np.log(dC_env[fmask]))
        # Infidelity decays at 4Dq^2, so restrict to > 1e-12 to stay well above float floor
        imask = infid_c > 1e-12
        ti, yi = t_centers[imask], infid_c[imask]
        XI = np.column_stack([np.ones_like(ti), np.log(ti), -ti])
        bI2, _, _ = ols_fit(XI, np.log(yi))

        print(
            f"    q={q:.1f}: 2Dq^2={rate2:.6f} (exact_gap={exact_gap:.6f}) | "
            f"win t=[{tf[0]:.0f},{tf[-1]:.0f}] | "
            f"pure_exp={b1[1]/(D*q**2):.4f}+/-{se1[1]/(D*q**2):.4f} | "
            f"t^a*exp: env={b2[2]/(D*q**2):.4f}+/-{se2[2]/(D*q**2):.4f} (a={b2[1]:+.3f}), "
            f"||dC||={bC2[2]/(D*q**2):.4f}, infid={bI2[2]/(D*q**2):.4f} (a={bI2[1]:+.3f}) | "
            f"omega={omega_fit:.4f} (2eps0={2*p_noflux['eps0']:.4f})"
        )
        key = f"q_{q:.1f}"
        summary["noflux"][key] = {
            "q": q,
            "rate_2Dq2": rate2,
            "exact_gap": exact_gap,
            "fit_window_t": [float(tf[0]), float(tf[-1])],
            "n_fit": int(len(tf)),
            "pure_exp_rate": float(b1[1]),
            "pure_exp_rate_se": float(se1[1]),
            "pure_exp_ratio_Dq2": float(b1[1] / (D * q**2)),
            "prefac_fit_rate": float(b2[2]),
            "prefac_fit_rate_se": float(se2[2]),
            "prefac_fit_ratio_Dq2": float(b2[2] / (D * q**2)),
            "prefac_fit_alpha": float(b2[1]),
            "dC_fit_ratio_Dq2": float(bC2[2] / (D * q**2)),
            "infid_fit_ratio_Dq2": float(bI2[2] / (D * q**2)),
            "infid_fit_alpha": float(bI2[1]),
            "omega_osc": omega_fit,
            "two_eps0_exact": float(2.0 * p_noflux["eps0"]),
        }
        arrays[f"c5_noflux_t_{key}"] = t_centers
        arrays[f"c5_noflux_env_{key}"] = env_amp
        arrays[f"c5_noflux_fine_t_{key}"] = fine_t
        arrays[f"c5_noflux_fine_dS_{key}"] = fine_dS

    # --- C. Bonus check: theta = 0 with the SAME kappa = sqrt(5)/2 as flux path ---
    p_nf_sk = model_params(theta=0.0, kappa=p_flux["kappa"])
    q = 0.2
    Delta = -2.0 * np.cosh(q)
    D_sk = p_nf_sk["D"]
    rate2_sk = 2.0 * D_sk * q**2
    sim_sk = MomentumRingSimulator(L, Delta, p_nf_sk["kappa"], 0.0)
    S_inf_sk = sim_sk.entropies_at_t(np.inf, [ell])[ell]
    per_sk = np.pi / p_nf_sk["eps0"]
    t_c_sk = np.linspace(250.0, 800.0, 14)
    env_sk = np.empty(len(t_c_sk))
    for i, tc in enumerate(t_c_sk):
        tw = np.linspace(tc - per_sk, tc + per_sk, 41)
        vals = np.array([sim_sk.entropies_at_t(tv, [ell])[ell] - S_inf_sk for tv in tw])
        env_sk[i] = 0.5 * (float(np.max(vals)) - float(np.min(vals)))
    X2_sk = np.column_stack([np.ones_like(t_c_sk), np.log(t_c_sk), -t_c_sk])
    b_sk, se_sk, _ = ols_fit(X2_sk, np.log(env_sk))
    print(
        f"  [C] Without flux, same kappa=sqrt(5)/2 (r0={p_nf_sk['r0']:.4f}, D={D_sk:.5f}, q=0.2): "
        f"gamma/(Dq^2)={b_sk[2]/(D_sk*q**2):.4f}+/-{se_sk[2]/(D_sk*q**2):.4f} (alpha={b_sk[1]:+.3f})"
    )
    summary["noflux_same_kappa"] = {
        "q": q,
        "r0": p_nf_sk["r0"],
        "D": D_sk,
        "rate_2Dq2": rate2_sk,
        "fit_window_t": [float(t_c_sk[0]), float(t_c_sk[-1])],
        "prefac_fit_ratio_Dq2": float(b_sk[2] / (D_sk * q**2)),
        "prefac_fit_ratio_se": float(se_sk[2] / (D_sk * q**2)),
        "prefac_fit_alpha": float(b_sk[1]),
    }

    return summary, arrays


def main() -> None:
    t0 = time.time()
    p = model_params(r0=0.5, theta=np.pi / 2.0)
    print(
        f"Standard model parameters: J={p['J']}, Omega={p['Omega']}, eta={p['eta']}, "
        f"theta=pi/2, r0={p['r0']}, kappa={p['kappa']:.6f}, eps0={p['eps0']:.6f}, D={p['D']:.6f}\n"
    )

    all_summary = {"params": p}
    all_arrays = {}

    all_summary["crosscheck"] = run_crosscheck(p)
    s1, a1 = run_c1(p)
    all_summary["C1"] = s1
    all_arrays.update(a1)

    s2, a2 = run_c2(p)
    all_summary["C2"] = s2
    all_arrays.update(a2)

    s3, a3 = run_c3(p)
    all_summary["C3"] = s3
    all_arrays.update(a3)

    s4, a4 = run_c4(p)
    all_summary["C4"] = s4
    all_arrays.update(a4)

    s5, a5 = run_c5(p)
    all_summary["C5"] = s5
    all_arrays.update(a5)

    DATA_DIR.mkdir(exist_ok=True, parents=True)
    np.savez(DATA_DIR / "results.npz", **all_arrays)

    print(f"\nSaved data to {DATA_DIR / 'results.npz'}.")
    print(f"Total runtime: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
