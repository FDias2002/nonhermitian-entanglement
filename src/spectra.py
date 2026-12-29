"""Spectral tables and checks for the three merging paths."""
import os, math
import numpy as np
import idplib as L
import figstyle as fs
DATA = None
PI = math.pi

J, OM, ETA = 1.0, 1.0, 0.5
R0 = 0.5                      # overlap at the merger on path A
KS_B = 1.0                    # k_* of panel (b)
KS_E = 0.4                    # k_* of the "apart" states of panel (e)
Q_GAP = 0.4                   # gapped side of path A: Delta = -2J cosh(Q_GAP)
KMAX_E = 0.8                  # k window of panel (e)
KS_PATH = 0.45                # the arrows of paths B and C start at this k_* (path B crosses the kappa of path A at k_* = 0.488)
NSEG = 241                    # points per segment of the k grids
EPS_K = 1e-10                 # the segment ends stay this far from the breakpoints


# ----------------------------------------------------------------------
# numerics
# ----------------------------------------------------------------------
def seg_grid(breaks, n=NSEG):
    """k grid made of segments between consecutive breakpoints, clustered at the segment ends
    (so that jumps, kinks and square-root cusps are resolved).  Returns (k, segment index)."""
    ks, seg = [], []
    u = 0.5 * (1 - np.cos(PI * np.linspace(0, 1, n)))
    for i in range(len(breaks) - 1):
        a, b = breaks[i] + EPS_K, breaks[i + 1] - EPS_K
        ks.append(a + (b - a) * u)
        seg.append(np.full(n, i))
    return np.concatenate(ks), np.concatenate(seg)


def bloch(k, p):
    """Quantities of the two modes at momenta k for the parameters p (dict of saw_block)."""
    H = L.saw_block(k, **p)
    lam = L.selected_root(H)
    eps = -2 * p['J'] * np.cos(k)
    P = L.symbol(H, lam)
    t = p['Om'] * (1 + p['eta'] * np.exp(1j * (p['th'] - k)))
    return dict(
        eps=eps,
        reE_p=0.5 * (eps + p['Dl']) + lam.real, reE_m=0.5 * (eps + p['Dl']) - lam.real,
        G_p=(0.5 * p['kap'] - lam.imag) / p['kap'], G_m=(0.5 * p['kap'] + lam.imag) / p['kap'],
        wb=P[..., 1, 1].real,
        coh=2 * np.real(np.conj(t) * P[..., 0, 1]) / np.abs(t))


def n_idp(p, n=20001):
    """Number of IDPs: zeros of Im lambda_k^2 at which lambda_k^2 > 0 (i.e. |t_k| > kappa/2)."""
    hk = lambda k: L.saw_block(k, **p)                                    # noqa: E731
    return sum(1 for z in L.im_zeros(hk, n=n) if L.lam2(hk(np.array(z))).real > 0)


def ep_lines(th, ks):
    """kappa of the exceptional points at -k_* and +k_*: kappa = 2 |t_{-+k_*}|."""
    return 2 * np.sqrt(L.t2(-ks, OM, ETA, th)), 2 * np.sqrt(L.t2(ks, OM, ETA, th))


def region(Dl, kap, th):
    """Number of IDPs predicted by the diagram."""
    if abs(Dl) >= 2 * J:
        return 0
    ks = math.acos(-Dl / (2 * J))
    return int(kap < 2 * math.sqrt(L.t2(ks, OM, ETA, th))) + int(kap < 2 * math.sqrt(L.t2(-ks, OM, ETA, th)))


def compute():
    os.makedirs(DATA, exist_ok=True)
    checks = {}

    # ---------------- (b) ----------------
    hk, p = L.path_A(KS_B, R0)
    k, seg = seg_grid([-PI, -KS_B, KS_B, PI])
    q = bloch(k, p)
    fs.write_csv(os.path.join(DATA, 'panel_b.csv'), [
        'Spectrum of the lossy sawtooth chain with two separated IDPs.',
        'path A: J = Omega = 1, eta = 0.5, theta = pi/2, r_0 = %g, k_* = %g, Delta = %.12g, kappa = %.12g' % (R0, KS_B, p['Dl'], p['kap']),
        'k: momentum (three segments cut at -k_*, +k_*; column segment);  eps: bare band -2J cos k;',
        'ReE_plus / ReE_minus: real part of E_pm(k) = (eps_k + Delta - i kappa)/2 +- lambda_k, Im lambda_k >= 0 (+: slower mode, occupied);',
        'Gamma_plus / Gamma_minus: decay rates kappa/2 -+ Im lambda_k in units of kappa.',
    ], ['k', 'segment', 'eps', 'ReE_plus', 'ReE_minus', 'Gamma_plus', 'Gamma_minus'],
        [k, seg, q['eps'], q['reE_p'], q['reE_m'], q['G_p'], q['G_m']])
    idps = []
    for z in L.im_zeros(hk):
        H = hk(np.array(z))
        lam = complex(L.selected_root(H))
        tt = math.sqrt(L.t2(z, OM, ETA, p['th']))
        wl = float(bloch(np.array(z - 1e-7), p)['wb'])
        wr = float(bloch(np.array(z + 1e-7), p)['wb'])
        cl = float(bloch(np.array(z - 1e-7), p)['coh'])
        cr = float(bloch(np.array(z + 1e-7), p)['coh'])
        idps.append(dict(
            k=float(z), lambda_re=lam.real, lambda_im=lam.imag, t_abs=tt,
            Gamma_plus_over_kappa=(0.5 * p['kap'] - lam.imag) / p['kap'],
            Gamma_minus_over_kappa=(0.5 * p['kap'] + lam.imag) / p['kap'],
            Gamma_diff_over_kappa=2 * abs(lam.imag) / p['kap'],
            r_direct=float(L.overlap_direct(H)), r_formula=float(L.overlap_formula(H)),
            r_kappa_over_2t=p['kap'] / (2 * tt),
            apex_weight_left=wl, apex_weight_right=wr, coherence_left=cl, coherence_right=cr,
            sqrt_1_minus_r2=math.sqrt(1 - (p['kap'] / (2 * tt)) ** 2)))
    fs.write_json(os.path.join(DATA, 'panel_b.json'), dict(
        description='Parameters and the two IDPs (zeros of Im lambda_k^2 with lambda_k^2 > 0). '
                    'apex_weight_left/right and coherence_left/right: |u^b_k|^2 and c_k at k -+ 1e-7.',
        params=p, r0=R0, kstar=KS_B, idps=idps))
    checks['i_idps_of_panel_b'] = idps

    # ---------------- (c), (d) ----------------
    ks = 0.5 * PI * (1 - np.cos(PI * np.linspace(0, 1, 801)))          # k_* in [0, pi], clustered at the ends
    Dl = -2 * J * np.cos(ks)
    lo, up = ep_lines(PI / 2, ks)
    d0, _ = ep_lines(0.0, ks)
    fs.write_csv(os.path.join(DATA, 'panel_cd_lines.csv'), [
        'Exceptional-point (EP) lines kappa = 2 |t_{-+k_*}| with Delta = -2J cos k_*, J = Omega = 1, eta = 0.5.',
        'kappa_EP_minus_c, kappa_EP_plus_c: theta = pi/2, EP at -k_* (lower line) and at +k_* (upper line);',
        'kappa_EP_d: theta = 0 (the two coincide).  Two IDPs below both lines, one between them, none above or for |Delta| > 2J.',
    ], ['kstar', 'Delta', 'kappa_EP_minus_c', 'kappa_EP_plus_c', 'kappa_EP_d'], [ks, Dl, lo, up, d0])
    kp = np.linspace(KS_PATH, 0.0, 201)
    pa = np.array([[L.path_A(x, R0)[1]['Dl'], L.path_A(x, R0)[1]['kap']] for x in np.linspace(KS_B, 0.0, 201)])
    pb = np.array([[L.path_B(x)[1]['Dl'], L.path_B(x)[1]['kap']] for x in kp])
    pc = np.array([[L.path_C(x)[1]['Dl'], L.path_C(x)[1]['kap']] for x in kp])
    fs.write_csv(os.path.join(DATA, 'panel_cd_paths.csv'), [
        'The three merging paths (arrows), all with Delta = -2J cos k_*.',
        'A (theta = pi/2): kappa = 2 r_0 |t_0| = %.12g, k_* from %g to 0 (columns kstar_A, Delta_A, kappa_A);' % (pa[0, 1], KS_B),
        'B (theta = pi/2): kappa = 2 sqrt(|t_0|^2 - 2 A_1 sin k_*), A_1 = 2 eta Omega^2 sin(theta) = 1, k_* from %g to 0;' % KS_PATH,
        'C (theta = 0):    kappa = 2 sqrt(|t_{k_*}|^2 - 2 sin k_*), k_* from %g to 0.' % KS_PATH,
    ], ['kstar_A', 'Delta_A', 'kappa_A', 'kstar_BC', 'Delta_B', 'kappa_B', 'Delta_C', 'kappa_C'],
        [np.linspace(KS_B, 0.0, 201), pa[:, 0], pa[:, 1], kp, pb[:, 0], pb[:, 1], pc[:, 0], pc[:, 1]])
    t0c, t0d = math.sqrt(L.t2(0.0, OM, ETA, PI / 2)), math.sqrt(L.t2(0.0, OM, ETA, 0.0))
    tpd = math.sqrt(L.t2(PI, OM, ETA, 0.0))
    fs.write_json(os.path.join(DATA, 'panel_cd.json'), dict(
        description='Special points: stars = tips where an EP line meets an annihilation line; '
                    'annihilation lines: Delta = -+2J, kappa below the tip.',
        c=dict(theta=PI / 2, stars=[[-2 * J, 2 * t0c], [2 * J, 2 * t0c]], annihilation_kappa_max=[2 * t0c, 2 * t0c],
               point_of_panel_b=[float(pa[0, 0]), float(pa[0, 1])],
               crossing_of_paths_A_and_B=dict(kstar=math.asin((t0c ** 2 - (R0 * t0c) ** 2) / 2),
                                              Delta=-2 * math.cos(math.asin((t0c ** 2 - (R0 * t0c) ** 2) / 2)),
                                              kappa=2 * R0 * t0c)),
        d=dict(theta=0.0, stars=[[-2 * J, 2 * t0d], [2 * J, 2 * tpd]], annihilation_kappa_max=[2 * t0d, 2 * tpd])))

    # check (iii): number of IDPs at random points of each region
    rng = np.random.default_rng(20261202)
    res = {}
    for tag, th in (('c_theta_pi_over_2', PI / 2), ('d_theta_0', 0.0)):
        pts = {0: [], 1: [], 2: []}
        side = []                                                    # region "no IDP" with |Delta| > 2J
        while min(len(v) for kk, v in pts.items() if not (kk == 1 and th == 0.0)) < 20 or len(side) < 20:
            Dv, kv = rng.uniform(-2.6, 2.6), rng.uniform(0.02, 3.4)
            nreg = region(Dv, kv, th)
            if abs(Dv) > 2 * J:
                if len(side) < 20:
                    side.append((Dv, kv))
            elif len(pts[nreg]) < 20:
                pts[nreg].append((Dv, kv))
        out = {}
        for lab, lst, nexp in (('two_IDPs', pts[2], 2), ('one_IDP', pts[1], 1), ('no_IDP_inside_band', pts[0], 0),
                               ('no_IDP_outside_band', side, 0)):
            if not lst:
                continue
            cnt = [n_idp(dict(J=J, Om=OM, eta=ETA, th=th, Dl=a, kap=b)) for a, b in lst]
            out[lab] = dict(points=len(lst), expected=nexp, counted=cnt, all_match=bool(all(c == nexp for c in cnt)))
        res[tag] = out
    checks['iii_regions'] = res

    # ---------------- (e) ----------------
    meta = {}
    expo = {}
    for scen, path in (('A', lambda x: L.path_A(x, R0)), ('B', L.path_B), ('C', L.path_C)):
        k, seg = seg_grid([-KMAX_E, -KS_E, 0.0, KS_E, KMAX_E])
        cols, names = [k, seg], ['k', 'segment']
        states = [('apart', path(KS_E)[1]), ('merged', path(0.0)[1])]
        if scen == 'A':
            pg = dict(path(0.0)[1])
            pg['Dl'] = -2 * J * math.cosh(Q_GAP)
            states.append(('gapped', pg))
        meta[scen] = {}
        for name, p in states:
            q = bloch(k, p)
            cols += [q['G_p'], q['G_m'], q['wb'], q['coh']]
            names += ['Gamma_plus_' + name, 'Gamma_minus_' + name, 'apex_' + name, 'coh_' + name]
            rp, rm = (L.saw_overlaps(KS_E, p) if name == 'apart' else L.saw_overlaps(0.0, p))
            meta[scen][name] = dict(params=p, n_idp=n_idp(p), r_plus=rp, r_minus=rm)
            if name == 'apart':
                e = 1e-7
                meta[scen][name].update(
                    apex_at_minus_kstar=[float(bloch(np.array(-KS_E - e), p)['wb']), float(bloch(np.array(-KS_E + e), p)['wb'])],
                    apex_at_plus_kstar=[float(bloch(np.array(KS_E - e), p)['wb']), float(bloch(np.array(KS_E + e), p)['wb'])],
                    coh_at_minus_kstar=[float(bloch(np.array(-KS_E - e), p)['coh']), float(bloch(np.array(-KS_E + e), p)['coh'])],
                    coh_at_plus_kstar=[float(bloch(np.array(KS_E - e), p)['coh']), float(bloch(np.array(KS_E + e), p)['coh'])])
        fs.write_csv(os.path.join(DATA, 'panel_e_%s.csv' % scen), [
            'Scenario %s (%s): decay rates and occupied Bloch state for k in [-%g, %g].' % (scen, {'A':'A: annihilation','B':'B: square-root EP','C':'C: linear EP'}[scen], KMAX_E, KMAX_E),
            'states: apart = k_* = %g; merged = k_* = 0%s; parameters in panel_e.json.' % (
                KS_E, '; gapped = Delta = -2J cosh(%g), same kappa' % Q_GAP if scen == 'A' else ''),
            'k: four segments cut at -k_*, 0, +k_* (column segment; the ends stay 1e-10 away from the cuts);',
            'Gamma_plus_*, Gamma_minus_*: kappa/2 -+ Im lambda_k in units of the kappa of that state (+: slower, occupied);',
            'apex_*: apex weight |u^b_k|^2 = P(k)[b,b] of the occupied mode;',
            'coh_*: c_k = 2 Re[t_k^* u^a_k (u^b_k)^*]/|t_k| = 2 Re[t_k^* P(k)[a,b]]/|t_k|.',
        ], names, cols)
        # check (ii): exponents of |u^b_k|^2 - |u^b_0|^2 (and of c_k - c_0) at the merger
        pm = path(0.0)[1]
        kk = np.geomspace(1e-4, 1e-2, 41)
        w0 = float(bloch(np.array(0.0), pm)['wb'])
        c0 = float(bloch(np.array(0.0), pm)['coh'])
        expo[scen] = {}
        for sgn, lab in ((1, 'k>0'), (-1, 'k<0')):
            qq = bloch(sgn * kk, pm)
            fw = np.polyfit(np.log(kk), np.log(np.abs(qq['wb'] - w0)), 1)
            fc = np.polyfit(np.log(kk), np.log(np.abs(qq['coh'] - c0)), 1)
            expo[scen][lab] = dict(apex_exponent=float(fw[0]), apex_prefactor=float(math.exp(fw[1])),
                                   apex_sign=float(np.sign(qq['wb'][-1] - w0)),
                                   coh_exponent=float(fc[0]), coh_prefactor=float(math.exp(fc[1])),
                                   coh_sign=float(np.sign(qq['coh'][-1] - c0)))
        expo[scen]['apex_at_k0'] = w0
        expo[scen]['coh_at_k0'] = c0
    fs.write_json(os.path.join(DATA, 'panel_e.json'), dict(
        description='Parameters of the states (dict of idplib.saw_block), number of IDPs, overlaps '
                    'r_pm = kappa/(2|t_{pm k_*}|), and values of |u^b_k|^2 and c_k at k_* -+ 1e-7 [left, right].',
        kstar_apart=KS_E, q_gap=Q_GAP, r0_A=R0, states=meta))
    checks['ii_exponents_at_merger'] = dict(
        description='log-log fit of |f(k) - f(0)| on |k| in [1e-4, 1e-2], f = apex weight |u^b_k|^2 and f = c_k', fits=expo)
    fs.write_json(os.path.join(DATA, 'checks.json'), checks)
    print('data written in', DATA)


