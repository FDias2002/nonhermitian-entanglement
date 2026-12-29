"""Lossy sawtooth chain and its imaginary Dirac points: data and drawing helpers.

Panels
  (a) Schematic.  Chain sites a_j (hopping J); lossy sites b_j, the upper vertex of the j-th triangle
      (energy Delta, loss rate 2 kappa: wavy arrows); couplings Omega (a_j - b_j) and eta Omega e^{i theta}
      (b_j - a_{j+1}); circular arrows: the magnetic flux through each triangle, set by the phase theta (the
      gauge-invariant phase around a triangle is theta + pi because the chain hopping is -J); shaded: a block A
      of ell consecutive unit cells (a_j, b_j) (three are drawn).
  (b) Re E_pm(k)/J (top) and Gamma_pm(k)/kappa (bottom) at Delta = -2J cos 1, kappa = sqrt(5)/2,
      theta = pi/2, eta = 1/2, J = Omega = 1, so that k_* = 1.  Thick black: the more slowly decaying mode (+),
      occupied in the no-click state; thin grey: the other mode; dashed: band omega_k = -2J cos k and level Delta.
      Dots: the IDPs at k = -+k_*, overlaps r_pm = kappa/(2|t_{pm k_*}|) = 0.39 (+k_*), 0.87 (-k_*).
      Double arrow: splitting 2 eps_+ of the real parts at +k_* (eps_pm = lambda_{pm k_*}).
  (c), (d) Number of IDPs in the (Delta, kappa) plane at theta = pi/2 (c) and theta = 0 (d): two (grey), one
      (light grey), none (white).  Thin black: the lines kappa = 2|t_{pm k_*}|, where H_k has an EP at k = pm k_*
      and the IDP there disappears alone; navy: band edges Delta = -+2J below the stars (the two IDPs
      merge there and annihilate); stars: (Delta, kappa) = (-+2J, 2|t_0|), (2J, 2|t_pi|), where the two IDPs
      merge at an EP (square-root EP with flux, linear EP without); arrows: the three merging paths in the
      outcome colours, open circles at their start; "(b)": the parameters of panel (b), start of the
      annihilation path.
      Horizontal axis: Delta on a nonlinear scale.  The plotted coordinate is
          s = k_* = arccos(-Delta/2J)      for |Delta| <= 2J,
          s = -arccosh(-Delta/2J)          for Delta < -2J,
          s = pi + arccosh(Delta/2J)       for Delta > 2J,
      so that Delta + 2J ~ J s|s| near the merging point; along the paths Delta + 2J ~ J k_*^2, and on a linear
      Delta axis they would be squeezed against the band edge.  Tick labels are values of Delta/J;
      the axis label says "(nonlinear scale)" because these ticks are unevenly spaced.

Model (J = Omega = 1, eta = 1/2):
  H_k = [[omega_k, t_k], [t_k^*, Delta - i kappa]],  omega_k = -2J cos k,  t_k = Omega (1 + eta e^{i(theta - k)}),
  E_pm(k) = (omega_k + Delta - i kappa)/2 +- lambda_k,  lambda_k^2 = ((omega_k - Delta + i kappa)/2)^2 + |t_k|^2,
  root with Im lambda_k >= 0, so that Gamma_pm = kappa/2 -+ Im lambda_k and the mode + decays more slowly.
  IDP at +k_* (-k_*) iff |Delta| < 2J and kappa < 2|t_{k_*}| (kappa < 2|t_{-k_*}|).
Paths (Delta = -2J cos k_* on all three):
  annihilation    theta = pi/2, kappa = 2 r0 |t_0| = sqrt(5)/2 (r0 = 1/2); drawn for 1 >= k_* >= 0;
  square-root EP  theta = pi/2, kappa = 2 (|t_0|^2 - 2 A1 sin k_*)^{1/2} = 2 (5/4 - 2 sin k_*)^{1/2},
                  A1 = 2 eta Omega^2 sin(theta) = 1; drawn for 0.4 >= k_* >= 0;
  linear EP       theta = 0, kappa = 2 (|t_{k_*}|^2 - 2 Omega^2 sin k_*)^{1/2} = 2 (5/4 + cos k_* - 2 sin k_*)^{1/2};
                  drawn for 0.4 >= k_* >= 0.
  (The square-root-EP path reaches kappa = sqrt(5)/2 at k_* = 0.488; starting the drawn EP paths at k_* = 0.4
  keeps them from crossing the annihilation path.)

Run compute() to write the panel data; draw_schematic, draw_b and draw_plane draw from the files in DATA.
"""
import math
import os

import numpy as np

import figstyle as fs

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data', 'fig2')
PI = math.pi

# ------------------------------------------------------------------------------------------------
# parameters
# ------------------------------------------------------------------------------------------------
J, OM, ETA = 1.0, 1.0, 0.5
TH_FLUX, TH_NOFLUX = PI / 2, 0.0
R0 = 0.5                                  # overlap at the merging point on the annihilation path
KS_B = 1.0                                # k_* of panel (b): Delta = -2J cos 1
KAPPA_B = 2 * R0 * math.sqrt(1 + ETA ** 2) * OM     # = sqrt(5)/2 = 2 r0 |t_0| at theta = pi/2
KS_A_START = 1.0                          # annihilation path drawn from k_* = 1 (the state of panel (b))
KS_EP_START = 0.4                         # EP paths drawn from k_* = 0.4
NSEG = 241                                # points per segment of the k grid of (b)
EPS_K = 1e-10                             # the segment ends stay this far from the IDPs


# ------------------------------------------------------------------------------------------------
# model (closed forms)
# ------------------------------------------------------------------------------------------------
def t_k(k, th):
    return OM * (1 + ETA * np.exp(1j * (th - np.asarray(k, float))))


def t2(k, th):
    """|t_k|^2 = Omega^2 [1 + eta^2 + 2 eta cos(k - theta)]."""
    return OM ** 2 * (1 + ETA ** 2 + 2 * ETA * np.cos(np.asarray(k, float) - th))


def spectrum(k, Dl, kap, th):
    """omega_k, Re E_pm, Gamma_pm/kappa and the selected root lambda_k (Im lambda >= 0)."""
    k = np.asarray(k, float)
    om = -2 * J * np.cos(k)
    d = 0.5 * (om - Dl + 1j * kap)
    lam = np.sqrt(d ** 2 + t2(k, th) + 0j)
    flip = (lam.imag < 0) | ((lam.imag == 0) & (lam.real < 0))
    lam = np.where(flip, -lam, lam)
    c = 0.5 * (om + Dl - 1j * kap)
    return dict(omega=om, ReE_plus=(c + lam).real, ReE_minus=(c - lam).real,
                Gamma_plus=(0.5 * kap - lam.imag) / kap, Gamma_minus=(0.5 * kap + lam.imag) / kap, lam=lam)


def s_of_delta(D):
    """Plotted horizontal coordinate of panels (c), (d) (see the docstring)."""
    D = np.atleast_1d(np.asarray(D, float))
    s = np.empty_like(D)
    m = np.abs(D) <= 2 * J
    s[m] = np.arccos(-D[m] / (2 * J))
    m = D < -2 * J
    s[m] = -np.arccosh(-D[m] / (2 * J))
    m = D > 2 * J
    s[m] = PI + np.arccosh(D[m] / (2 * J))
    return s


def kappa_path(name, ks):
    ks = np.asarray(ks, float)
    if name == 'annihilation':
        return np.full_like(ks, KAPPA_B)
    if name == 'sqrt_ep':
        A1 = 2 * ETA * OM ** 2 * math.sin(TH_FLUX)
        return 2 * np.sqrt(t2(0.0, TH_FLUX) - 2 * A1 * np.sin(ks))
    if name == 'linear_ep':
        return 2 * np.sqrt(t2(ks, TH_NOFLUX) - 2 * OM ** 2 * np.sin(ks))
    raise ValueError(name)


def seg_grid(breaks, n=NSEG):
    """k grid made of segments between breakpoints, clustered at the segment ends."""
    ks, seg = [], []
    u = 0.5 * (1 - np.cos(PI * np.linspace(0, 1, n)))
    for i in range(len(breaks) - 1):
        a, b = breaks[i] + EPS_K, breaks[i + 1] - EPS_K
        ks.append(a + (b - a) * u)
        seg.append(np.full(n, i))
    return np.concatenate(ks), np.concatenate(seg)


# ------------------------------------------------------------------------------------------------
# data
# ------------------------------------------------------------------------------------------------
def compute(write_b=True, write_cd=True):
    os.makedirs(DATA, exist_ok=True)
    Dl_b = -2 * J * math.cos(KS_B)
    if write_b:
        # ---- (b) ----
        k, seg = seg_grid([-PI, -KS_B, KS_B, PI])
        q = spectrum(k, Dl_b, KAPPA_B, TH_FLUX)
        fs.write_csv(os.path.join(DATA, 'panel_b.csv'), [
            'Fig. 2(b): spectrum of the Bloch Hamiltonian of the lossy sawtooth chain with two IDPs.',
            'J = Omega = 1, eta = 0.5, theta = pi/2, Delta = -2J cos(1) = %.12g, kappa = sqrt(5)/2 = %.12g (k_* = 1).'
            % (Dl_b, KAPPA_B),
            'k: momentum on three segments cut at -k_*, +k_* (column segment; ends 1e-10 away from the cuts);',
            'omega: bare band -2J cos k (units of J); ReE_plus, ReE_minus: Re E_pm(k)/J, E_pm = (omega_k + Delta - i kappa)/2'
            ' +- lambda_k with Im lambda_k >= 0 (+: slower mode, occupied);',
            'Gamma_plus, Gamma_minus: decay rates (kappa/2 -+ Im lambda_k)/kappa.',
            'Produced by model.py compute() (closed forms of the Bloch spectrum and lambda_k^2).',
        ], ['k', 'segment', 'omega', 'ReE_plus', 'ReE_minus', 'Gamma_plus', 'Gamma_minus'],
            [k, seg, q['omega'], q['ReE_plus'], q['ReE_minus'], q['Gamma_plus'], q['Gamma_minus']])
        # IDPs of (b): closed forms
        rows = []
        for sgn in (+1, -1):
            kk = sgn * KS_B
            tt = math.sqrt(t2(kk, TH_FLUX))
            eps = math.sqrt(tt ** 2 - KAPPA_B ** 2 / 4)
            t = complex(t_k(kk, TH_FLUX))
            up = np.array([t, eps - 0.5j * KAPPA_B]) / math.sqrt(2) / tt      # u^(+) at lambda = +eps
            um = np.array([t, -eps - 0.5j * KAPPA_B]) / math.sqrt(2) / tt     # u^(-) at lambda = +eps
            rows.append([sgn, kk, Dl_b, tt, eps, KAPPA_B / (2 * tt), abs(np.vdot(up, um))])
        rows = np.array(rows)
        fs.write_csv(os.path.join(DATA, 'panel_b_idps.csv'), [
            'Fig. 2(b): the two IDPs (k = +-k_*, k_* = 1) at the parameters of panel_b.csv.',
            'sign: +1 for +k_*, -1 for -k_*; t_abs = |t_{pm k_*}|; eps = eps_pm = (|t|^2 - kappa^2/4)^{1/2} (half the',
            'splitting of Re E at the IDP); r_formula = kappa/(2|t|); r_eigvec = |u^(+)dagger u^(-)| of the',
            'normalized right eigenvectors (t_k, +-eps - i kappa/2)/(2^{1/2}|t|).  Produced by model.py compute().',
        ], ['sign', 'k', 'Delta', 't_abs', 'eps', 'r_formula', 'r_eigvec'], [rows[:, i] for i in range(7)], fmt='%.12g')

    if write_cd:
        # ---- (c), (d): EP lines on |Delta| <= 2J ----
        s = 0.5 * PI * (1 - np.cos(PI * np.linspace(0, 1, 801)))            # k_* in [0, pi]
        fs.write_csv(os.path.join(DATA, 'panel_cd_lines.csv'), [
            'Fig. S1: exceptional-point (EP) lines kappa = 2|t_{pm k_*}| with Delta = -2J cos k_*, J = Omega = 1, eta = 0.5.',
            'kstar = plotted coordinate s for |Delta| <= 2J; kappa_EP_plus_c / kappa_EP_minus_c: theta = pi/2, EP at +k_* / -k_*;',
            'kappa_EP_d: theta = 0 (the two coincide).  Two IDPs below both lines, one between them, none above them or for',
            '|Delta| > 2J.  Produced by model.py compute().',
        ], ['kstar', 'Delta', 'kappa_EP_plus_c', 'kappa_EP_minus_c', 'kappa_EP_d'],
            [s, -2 * J * np.cos(s), 2 * np.sqrt(t2(s, TH_FLUX)), 2 * np.sqrt(t2(-s, TH_FLUX)),
             2 * np.sqrt(t2(s, TH_NOFLUX))])

        # ---- (c), (d): paths ----
        ka = np.linspace(KS_A_START, 0.0, 201)
        ke = np.linspace(KS_EP_START, 0.0, 161)
        kall = np.unique(np.concatenate([ka, ke]))[::-1]

        def on(name, kmax):
            out = np.full_like(kall, np.nan)
            m = kall <= kmax + 1e-12
            out[m] = kappa_path(name, kall[m])
            return out
        fs.write_csv(os.path.join(DATA, 'panel_cd_paths.csv'), [
            'Fig. S1: the three paths (Delta = -2J cos k_* on all three; nan where a path is not drawn).',
            'kappa_annihilation: theta = pi/2, kappa = 2 r0 |t_0| = sqrt(5)/2 (r0 = 1/2), k_* from 1 to 0;',
            'kappa_sqrt_ep: theta = pi/2, kappa = 2 (|t_0|^2 - 2 A1 sin k_*)^{1/2}, A1 = 2 eta Omega^2 sin(theta) = 1, k_* from 0.4 to 0;',
            'kappa_linear_ep: theta = 0, kappa = 2 (|t_{k_*}|^2 - 2 Omega^2 sin k_*)^{1/2}, k_* from 0.4 to 0.',
            'Produced by model.py compute().',
        ], ['kstar', 'Delta', 'kappa_annihilation', 'kappa_sqrt_ep', 'kappa_linear_ep'],
            [kall, -2 * J * np.cos(kall), on('annihilation', KS_A_START), on('sqrt_ep', KS_EP_START),
             on('linear_ep', KS_EP_START)])

        t0f, t0n, tpn = math.sqrt(t2(0.0, TH_FLUX)), math.sqrt(t2(0.0, TH_NOFLUX)), math.sqrt(t2(PI, TH_NOFLUX))
        tpf = math.sqrt(t2(PI, TH_FLUX))
        fs.write_json(os.path.join(DATA, 'panel_cd_points.json'), dict(
            description='Fig. S1: stars = end points of the band-edge lines, where the two IDPs merge at an EP '
                        '(kappa = 2|t_0| at Delta = -2J, 2|t_pi| at Delta = +2J); band-edge (annihilation) lines: '
                        'Delta = -+2J for kappa below the star.  circles = start of the drawn paths [Delta, kappa, k_*].  '
                        'Produced by model.py compute().',
            c=dict(theta=TH_FLUX, stars=[[-2 * J, 2 * t0f], [2 * J, 2 * tpf]]),
            d=dict(theta=TH_NOFLUX, stars=[[-2 * J, 2 * t0n], [2 * J, 2 * tpn]]),
            circles=dict(annihilation=[-2 * J * math.cos(KS_A_START), KAPPA_B, KS_A_START],
                         sqrt_ep=[-2 * J * math.cos(KS_EP_START), float(kappa_path('sqrt_ep', KS_EP_START)), KS_EP_START],
                         linear_ep=[-2 * J * math.cos(KS_EP_START), float(kappa_path('linear_ep', KS_EP_START)),
                                    KS_EP_START]),
            panel_b=dict(Delta=Dl_b, kappa=KAPPA_B, theta=TH_FLUX, kstar=KS_B)))
    print('data written in', DATA)


# ------------------------------------------------------------------------------------------------
# drawing helpers
# ------------------------------------------------------------------------------------------------
def plot_seg(ax, k, seg, y, **kw):
    for s in np.unique(seg):
        m = seg == s
        ax.plot(k[m], y[m], **kw)


def arrow_head(ax, tip, direction, color, length=0.11, width=0.075, zorder=6, edge_lw=0.3):
    """Filled triangular head at `tip` pointing along `direction` (lengths in inches; works on any linear axes)."""
    from matplotlib.patches import Polygon
    tr = ax.transData
    p_tip = tr.transform(tip)
    d = np.asarray(direction, float)
    p_dir = tr.transform(np.asarray(tip) + 1e-3 * d) - p_tip
    u = p_dir / np.hypot(*p_dir)
    n = np.array([-u[1], u[0]])
    dpi = ax.figure.dpi
    L, W = length * dpi, width * dpi
    base = p_tip - u * L
    pts = np.array([p_tip, base + n * W / 2, base + u * 0.22 * L, base - n * W / 2])
    pts = tr.inverted().transform(pts)
    ax.add_patch(Polygon(pts, closed=True, fc=color, ec=color, lw=edge_lw, zorder=zorder, joinstyle='round'))


def draw_path(ax, x, y, color, zorder=6, start_marker=True):
    """Path from (x[0], y[0]) to (x[-1], y[-1]): line, filled head at the end, open circle at the start.
    A white underlay (2.2 pt wider) separates the path from the grey regions and from the lines it crosses."""
    x, y = np.asarray(x), np.asarray(y)
    tip, dirn = (x[-1], y[-1]), (x[-1] - x[-4], y[-1] - y[-4])
    ax.plot(x[:-1], y[:-1], color=fs.WHITE, lw=fs.LW + 2.2, zorder=zorder - 0.5, solid_capstyle='round')
    arrow_head(ax, tip, dirn, fs.WHITE, zorder=zorder - 0.4, edge_lw=2.2)
    ax.plot(x[:-1], y[:-1], color=color, lw=fs.LW, zorder=zorder, solid_capstyle='butt')
    arrow_head(ax, tip, dirn, color, zorder=zorder + 0.1)
    if start_marker:
        ax.plot([x[0]], [y[0]], ls='none', marker='o', ms=fs.MS, mfc=fs.WHITE, mec=color, mew=fs.MEW,
                zorder=zorder + 0.2)


def trim_to_head(x, y, ax, gap_in):
    """Shorten a polyline (in display space) so that it ends gap_in inches before its last point."""
    tr = ax.transData
    P = tr.transform(np.column_stack([x, y]))
    seg = np.hypot(*np.diff(P, axis=0).T)
    rem = np.cumsum(seg[::-1])[::-1]                # length from each point to the end
    g = gap_in * ax.figure.dpi
    keep = rem > g
    i = int(np.nonzero(keep)[0][-1]) if keep.any() else 0
    a, b = P[i], P[i + 1]
    t = (rem[i] - g) / seg[i]
    end = a + t * (b - a)
    Q = np.vstack([P[:i + 1], end])
    Q = tr.inverted().transform(Q)
    return Q[:, 0], Q[:, 1]


def flux_loop(ax, centre, rad, color, lw=0.65):
    """Small clockwise circular arrow (the circulation a_j -> b_j -> a_{j+1} -> a_j is clockwise)."""
    cx, cy = centre
    ang = np.radians(np.linspace(100, -178, 90))
    ax.plot(cx + rad * np.cos(ang), cy + rad * np.sin(ang), color=color, lw=lw, zorder=2.5,
            solid_capstyle='butt')
    a_end = ang[-1]
    tang = np.array([math.sin(a_end), -math.cos(a_end)])                 # clockwise tangent
    tip = (cx + rad * math.cos(a_end) + 0.06 * tang[0], cy + rad * math.sin(a_end) + 0.06 * tang[1])
    arrow_head(ax, tip, tang, color, length=0.046, width=0.037, zorder=2.6, edge_lw=0.2)


# ------------------------------------------------------------------------------------------------
# panels
# ------------------------------------------------------------------------------------------------
H_TRI = 0.82                               # height of the triangles of the schematic (lattice spacing = 1)


def draw_schematic(ax, xlim, ylim):
    """Limits are set first: the arrowheads of the flux loops are sized in display space."""
    from matplotlib.patches import FancyBboxPatch
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect('equal')
    ax.apply_aspect()
    ax.axis('off')
    h, Ra, Rb = H_TRI, 0.145, 0.16
    site, lossy, loss = fs.SKETCH['site'], fs.SKETCH['lossy'], fs.SKETCH['loss']
    A = [(float(j), 0.0) for j in range(5)]
    B = [(j + 0.5, h) for j in range(4)]
    # block A of ell = 3 unit cells (a_j, b_j), j = 1, 2, 3: a pale rounded box behind the sites
    ax.add_patch(FancyBboxPatch((0.74, -0.33), 3.02, h + 0.33 + 0.27,
                                boxstyle='round,pad=0,rounding_size=0.14', fc=fs.tint(site, 0.87), ec='none',
                                zorder=0.2))
    for p0, p1 in (((-0.55, 0.0), (0.0, 0.0)), ((4.0, 0.0), (4.55, 0.0))):      # the chain goes on
        fs.bond(ax, p0, p1, color=fs.GUIDE, lw=1.1, ls=(0, (1.0, 1.8)), zorder=1)
    for j in range(4):
        fs.bond(ax, A[j], A[j + 1], lw=1.25)                               # J
        fs.bond(ax, A[j], B[j], lw=1.0)                                    # Omega
        fs.bond(ax, B[j], A[j + 1], lw=0.7, color=fs.SKETCH['weak'])       # eta Omega e^{i theta}
    for p in A:
        fs.sphere(ax, p, Ra, site)
    for p in B:
        fs.sphere(ax, p, Rb, lossy)
        fs.wavy_arrow(ax, (p[0], p[1] + 0.25), (p[0], p[1] + 0.80), color=loss, lw=0.9, waves=2.5)
    # flux through every triangle: clockwise circular arrows around the incentre (j + 1/2, 0.28)
    for j in range(4):
        flux_loop(ax, (j + 0.5, 0.285), 0.125, fs.MUTED)
    kw = dict(size=fs.FS_LABEL, color=fs.INK, zorder=5)
    ax.text(0.5, -0.09, r'$J$', ha='center', va='top', **kw)
    ax.text(0.13, 0.43, r'$\Omega$', ha='right', va='center', **kw)
    ax.text(3.88, 0.43, r'$\eta\Omega\,e^{i\theta}$', ha='left', va='center', **kw)
    ax.text(3.72, h, r'$\Delta$', ha='left', va='center', **kw)
    ax.text(3.64, h + 0.60, r'$2\kappa$', ha='left', va='center', size=fs.FS_LABEL, color=fs.ink_of(loss), zorder=5)
    kn = dict(size=fs.FS_NOTE, color=fs.MUTED, zorder=5)
    ax.text(1.0, -0.19, r'$a_j$', ha='center', va='top', **kn)
    ax.text(2.0, -0.19, r'$a_{j+1}$', ha='center', va='top', **kn)
    ax.text(1.29, h + 0.10, r'$b_j$', ha='right', va='bottom', **kn)
    ax.text(2.25, -0.42, r'block $A$: $\ell$ unit cells', ha='center', va='top', size=fs.FS_NOTE, color=fs.INK,
            zorder=5)
    for art in ax.get_children():                     # nothing of the sketch is clipped by the axes box
        art.set_clip_on(False)


def draw_b(axE, axG):
    c = fs.read_csv(os.path.join(DATA, 'panel_b.csv'))
    idp = fs.read_csv(os.path.join(DATA, 'panel_b_idps.csv'))
    k, seg = c['k'], c['segment']
    Dl = float(idp['Delta'][0])
    for ax in (axE, axG):
        for z in (-KS_B, KS_B):
            ax.axvline(z, color=fs.RULE, ls=(0, (1.0, 1.6)), lw=0.7, zorder=1)
        ax.set_xlim(-PI, PI)
        ax.set_xticks([-PI, -KS_B, 0, KS_B, PI])
    # top: real parts (bare band from the data column omega, bare level Delta)
    axE.plot(k, c['omega'], color=fs.GUIDE, ls=(0, (3.0, 2.0)), lw=fs.LW_GUIDE, zorder=2)
    axE.axhline(Dl, color=fs.GUIDE, ls=(0, (3.0, 2.0)), lw=fs.LW_GUIDE, zorder=2)
    plot_seg(axE, k, seg, c['ReE_minus'], color=fs.GUIDE, lw=fs.LW_THIN, zorder=3)
    plot_seg(axE, k, seg, c['ReE_plus'], color=fs.INK, lw=fs.LW, zorder=4)
    axE.set_ylim(-3.1, 2.9)
    axE.set_yticks([-2, 0, 2])
    axE.set_xticklabels([])
    axE.set_ylabel(r'$\mathrm{Re}\,E_\pm/J$')
    axE.text(2.62, 0.80, r'$\omega_k$', color=fs.MUTED, size=fs.FS_NOTE, ha='center', va='center')
    axE.text(-2.75, Dl + 0.50, r'$\Delta$', color=fs.MUTED, size=fs.FS_NOTE, ha='center', va='center')
    # splitting 2 eps_+ of the real parts at +k_* (drawn on the IDP; Re E_pm = Delta +- eps_+ there)
    ep = float(idp['eps'][idp['sign'] > 0][0])
    fs.arrow(axE, (KS_B, Dl - ep), (KS_B, Dl + ep), color=fs.INK, lw=0.6, both=True, head_length=3.2,
             head_width=2.2, zorder=5)
    t = axE.text(KS_B + 0.12, Dl - 0.58, r'$2\varepsilon_+$', ha='left', va='center', size=fs.FS_NOTE,
                 color=fs.INK, zorder=6)
    t.set_path_effects(fs.halo(2.0))
    # bottom: decay rates
    axG.plot(k, c['Gamma_minus'], color=fs.GUIDE, lw=fs.LW_THIN, zorder=3)
    axG.plot(k, c['Gamma_plus'], color=fs.INK, lw=fs.LW, zorder=4)
    axG.plot([-KS_B, KS_B], [0.5, 0.5], ls='none', marker='o', ms=3.6, mfc=fs.INK, mec=fs.WHITE, mew=0.6, zorder=6)
    rp = float(idp['r_formula'][idp['sign'] > 0][0])
    rm = float(idp['r_formula'][idp['sign'] < 0][0])
    # labels on the horizontal line through each IDP, in the sector between the two curves (the crossing at
    # +k_* is shallow, eps_+ = 1.33, so its label sits further out than the one at -k_*, eps_- = 0.31)
    axG.text(KS_B + 0.40, 0.5, r'$r_+=%.2f$' % rp, ha='left', va='center', size=fs.FS_NOTE, color=fs.INK)
    axG.text(-KS_B - 0.19, 0.5, r'$r_-=%.2f$' % rm, ha='right', va='center', size=fs.FS_NOTE, color=fs.INK)
    axG.text(0.0, 0.81, r'$\Gamma_-$', ha='center', va='center', size=fs.FS_NOTE, color=fs.MUTED)
    axG.text(0.0, 0.17, r'$\Gamma_+$', ha='center', va='center', size=fs.FS_NOTE, color=fs.INK)
    axG.set_ylim(0, 1)
    axG.set_yticks([0, 0.5, 1])
    axG.set_xticklabels([r'$-\pi$', r'$-k_*$', '0', r'$k_*$', r'$\pi$'])
    axG.set_xlabel(r'momentum, $k$')
    axG.set_ylabel(r'$\Gamma_\pm/\kappa$')
    fs.clean_ticks(axE, 'y')
    fs.clean_ticks(axG, 'y')
    return rp, rm


S_LIM = (-1.40, PI + 0.30)                  # plotted s range of (c), (d)
DELTA_TICKS = [-3, -2, -1, 0, 1, 2]
DELTA_MINOR = [-3.5, -2.5, -1.5, -0.5, 0.5, 1.5]
FILL_TWO, FILL_ONE = '#E4E4E4', '#F3F3F3'   # two IDPs, one IDP (no IDP: white)


def draw_plane(ax, which):
    ln = fs.read_csv(os.path.join(DATA, 'panel_cd_lines.csv'))
    pt = fs.read_csv(os.path.join(DATA, 'panel_cd_paths.csv'))
    jp = fs.read_json(os.path.join(DATA, 'panel_cd_points.json'))
    s = ln['kstar']
    ax.set_xlim(*S_LIM)
    ax.set_ylim(0, 3.4)
    if which == 'c':
        up, lo = ln['kappa_EP_plus_c'], ln['kappa_EP_minus_c']
        top, bot = np.maximum(up, lo), np.minimum(up, lo)
        ax.fill_between(s, 0, bot, color=FILL_TWO, lw=0, zorder=0)
        ax.fill_between(s, bot, top, color=FILL_ONE, lw=0, zorder=0)
        ax.plot(s, up, color=fs.INK, lw=0.7, zorder=2)
        ax.plot(s, lo, color=fs.INK, lw=0.7, zorder=2)
        stars, scol = jp['c']['stars'], fs.outcome_color('sqrt_ep')
    else:
        d0 = ln['kappa_EP_d']
        ax.fill_between(s, 0, d0, color=FILL_TWO, lw=0, zorder=0)
        ax.plot(s, d0, color=fs.INK, lw=0.7, zorder=2)
        stars, scol = jp['d']['stars'], fs.outcome_color('linear_ep')
    navy = fs.outcome_color('annihilation')
    for (D, kap) in stars:
        xs = float(s_of_delta(D)[0])
        ax.plot([xs, xs], [0, kap], color=navy, lw=1.7, zorder=3, solid_capstyle='butt')
        ax.plot([xs], [kap], ls='none', marker='*', ms=9.0, mfc=scol, mec=fs.WHITE, mew=0.5, zorder=8)
    # paths
    paths = (('annihilation', 'sqrt_ep') if which == 'c' else ('linear_ep',))
    for name in paths:
        m = np.isfinite(pt['kappa_' + name])
        x = s_of_delta(pt['Delta'][m])
        y = pt['kappa_' + name][m]
        col = fs.outcome_color(name)
        gap = 0.075 if name != 'annihilation' else 0.035
        xt, yt = trim_to_head(x, y, ax, gap)
        draw_path(ax, xt, yt, col)
    # ticks: values of Delta/J on the nonlinear axis
    ax.set_xticks(s_of_delta(DELTA_TICKS))
    ax.set_xticklabels([('%d' % v).replace('-', '−') for v in DELTA_TICKS])
    ax.set_xticks(s_of_delta(DELTA_MINOR), minor=True)
    ax.tick_params(axis='x', which='minor', length=fs.TICK_MINOR, width=0.45)
    ax.set_yticks([0, 1, 2, 3])
    fs.clean_ticks(ax, 'y')
    # the Delta/J ticks are unevenly spaced on this axis; the label says so
    ax.set_xlabel(r'detuning, $\Delta/J$ (nonlinear scale)')
    ax.set_ylabel(r'loss, $\kappa/J$')          # the loss rate of a lossy site is 2 kappa (panel a)
    # labels
    kn = dict(size=fs.FS_NOTE, color=fs.MUTED, ha='center', va='center', zorder=7)
    xl = -0.07                                         # right edge of the outcome labels (left of the band edge)
    ax.text(-0.70, 0.40, 'no IDP', **kn)               # beyond the band edge, Delta < -2J
    if which == 'c':
        ax.text(2.25, 0.42, 'two IDPs', **kn)
        ax.text(PI / 2, 2.0, 'one IDP', **kn)
        ax.text(2.85, 3.12, 'no IDP', **kn)
        fs.direct_label(ax, xl, KAPPA_B, 'annihilation', color=navy, dx=0, ha='right')
        fs.direct_label(ax, xl, stars[0][1], 'square-root EP', color=scol, dx=-3, ha='right')
        cir = jp['circles']['annihilation']
        ax.text(float(s_of_delta(cir[0])[0]), cir[1] - 0.2, '(b)', ha='center', va='top', size=fs.FS_NOTE,
                color=fs.MUTED, zorder=7)
    else:
        ax.text(PI / 2, 0.75, 'two IDPs', **kn)
        ax.text(2.6, 2.55, 'no IDP', **kn)
        fs.direct_label(ax, xl, stars[0][1], 'linear EP', color=scol, dx=-3, ha='right')


