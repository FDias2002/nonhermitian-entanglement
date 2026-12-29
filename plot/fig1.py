"""Figure 1: crossover function G_r(x) as a colour map, with 1% boundaries and overlay paths.

Draws the map of G_r(x) over the scaling variable x = ell k_* and overlap r, white contours,
the two 1% lines, and overlays at fixed block length ell = 64. Data are read from data/fig1/.
"""
import math
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
import figstyle as fs  # noqa: E402

NAME = 'fig1_map'
DATA = os.path.join(HERE, '..', 'data', 'fig1')
INPUTS = os.path.join(ROOT, 'data', 'inputs')

# ---------------------------------------------------------------------------------------------
# parameters
# ---------------------------------------------------------------------------------------------
XLO, XHI = 0.05, 200.0          # x range of the map
GMAX = 5.0                      # top of the colour scale (max of G on the grid: 4.984)
GAMMA = 0.5                     # PowerNorm exponent
LEVELS = [0.1, 0.25, 0.5, 1, 2, 3, 4]
R_LINES_MAX = 0.97              # the 1% lines are drawn for r <= 0.97
ELL = 64                        # block length of the overlay
KS_MAX = 0.4                    # largest k_* of the overlay (matching Fig. 3)
X_TIP = 0.066                   # tip of the annihilation arrow (toward small x)
R0 = 0.5                        # overlap at the merging point on the annihilation path

# Machado et al. (2009) colour-vision-deficiency matrices (severity 1, linear RGB)
CVD = {'deutan': np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413],
                           [-0.011820, 0.042940, 0.968881]]),
       'protan': np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216],
                           [-0.003882, -0.048116, 1.051998]]),
       'tritan': np.array([[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602],
                           [0.004733, 0.691367, 0.303900]])}

# ---------------------------------------------------------------------------------------------
# colour map: cream -> terracotta -> dark brown, L* linear in the normalized value
# ---------------------------------------------------------------------------------------------
L_TOP, L_BOT = 97.0, 15.0
_CTRL_V = [0.0, 0.146, 0.366, 0.537, 0.817, 1.0]        # = L* 97, 85, 67, 53, 30, 15
_CTRL_C = [6.0, 26.0, 40.0, 47.0, 39.0, 24.0]           # CIELCh chroma
_CTRL_H = [86.0, 76.0, 52.0, 46.0, 40.0, 36.0]          # CIELCh hue (deg)


def build_cmap(n_stops=33):
    from matplotlib.colors import LinearSegmentedColormap, to_hex
    from scipy.interpolate import PchipInterpolator
    v = np.linspace(0.0, 1.0, n_stops)
    L = L_TOP + (L_BOT - L_TOP) * v
    C = PchipInterpolator(_CTRL_V, _CTRL_C)(v)
    h = np.radians(PchipInterpolator(_CTRL_V, _CTRL_H)(v))
    rgb = fs.lab_to_rgb(np.stack([L, C * np.cos(h), C * np.sin(h)], -1))
    gamut = float(np.max(np.abs(rgb - np.clip(rgb, 0, 1))))
    rgb = np.clip(rgb, 0, 1)
    hexes = [to_hex(c) for c in rgb]
    cmap = LinearSegmentedColormap.from_list('idp_terracotta', hexes, N=512)
    return cmap, hexes, gamut


def lightness_checks(cmap):
    """L* along the map in normal vision and under the three CVD simulations."""
    v = np.linspace(0, 1, 512)
    rgb = cmap(v)[:, :3]
    out = {}
    for name in ('normal', 'deutan', 'protan', 'tritan'):
        x = rgb if name == 'normal' else np.clip(fs._lin_to_srgb(fs._srgb_to_lin(rgb) @ CVD[name].T), 0, 1)
        L = fs.rgb_to_lab(x)[:, 0]
        out[name] = dict(L_top=float(L[0]), L_bottom=float(L[-1]), monotonic=bool(np.all(np.diff(L) < 0)),
                         min_step_per_unit_v=float(np.min(-np.diff(L)) * (len(v) - 1)))
    Ln = fs.rgb_to_lab(rgb)[:, 0]
    out['max_dev_from_linear'] = float(np.max(np.abs(Ln - (Ln[0] + (Ln[-1] - Ln[0]) * v))))
    return out


# ---------------------------------------------------------------------------------------------
# data of the map and of the 1% lines (copied from data/inputs with values unchanged)
# ---------------------------------------------------------------------------------------------
def stage():
    os.makedirs(DATA, exist_ok=True)
    m = fs.read_csv(os.path.join(INPUTS, 'map.csv'))
    fs.write_csv(os.path.join(DATA, 'map_G.csv'), [
        'Fig. 1 colour map and contours: the crossover function G_r(x) on the map grid.',
        'Columns: r, x, G.',
        'G = G_r(x) = 2 sum_m h(nu_m),  h(p) = -p ln p - (1 - p) ln(1 - p),',
        'nu_m (1 - nu_m) = (1 - r^2) gamma_m (1 - gamma_m) (smaller root),',
        'gamma_m = eigenvalues of the sine kernel sin(u - v)/[pi (u - v)] on [0, x].',
        'Grid: 66 values of r (60 equally spaced in [0, 0.99] plus 0.993, 0.996, 0.998, 0.999, 0.9995,',
        '0.9999) x 120 values of x log-spaced in [0.05, 200]; row-major (r outer).',
    ], ['r', 'x', 'G'], [m['r'], m['x'], m['G']])
    b = fs.read_csv(os.path.join(INPUTS, 'boundaries.csv'))
    fs.write_csv(os.path.join(DATA, 'one_percent_lines.csv'), [
        'Fig. 1 dashed lines: where the two limiting forms of G_r(x) deviate from it by 1%.',
        'The figure draws the rows with r <= 0.97.',
        'x_small = smallest x at which |2 h(nu(x/pi; r)) / G_r(x) - 1| = 0.01 (one-mode small-x form);',
        'x_large = largest x at which |[2 B ln(2x) + Upsilon] / G_r(x) - 1| = 0.01 (large-x form), with',
        'B = zeta(r) (coefficient of ln ell of one isolated IDP) and Upsilon = mean of',
        'G_r(x) - 2 B ln(2x) over x = 150, 160, ..., 300.',
    ], ['r', 'B', 'Upsilon', 'x_small', 'x_large'],
        [b['r'], b['B'], b['Upsilon'], b['x_small'], b['x_large']])



def head_with_halo(ax, tail, tip, length=4.8, width=4.0, halo_lw=2.2, colour=fs.INK, zorder=5.0,
                   shaft_lw=None):
    """Filled triangular arrowhead at `tip` pointing away from `tail` (data coordinates), drawn as a
    polygon whose vertices are computed in display space (its shape does not depend on the log axis)
    and converted back to data coordinates; a white round-joined copy underneath is the halo.
    length, width in points.  With shaft_lw, also draws the shaft from `tail` to the head (with halo).
    (A FancyArrowPatch with a halo path effect loses the fill of its head in the PDF backend.)
    Call after the axes position, scales and limits are final."""
    from matplotlib.patches import Polygon
    fig = ax.figure
    px = fig.dpi / 72.0
    T = ax.transData
    p0, p1 = T.transform(np.array([tail, tip], float))
    u = (p1 - p0) / np.hypot(*(p1 - p0))
    n = np.array([-u[1], u[0]])
    base = p1 - u * length * px
    verts = np.array([p1, base + n * 0.5 * width * px, base + u * 0.18 * length * px,
                      base - n * 0.5 * width * px])
    vd = T.inverted().transform(verts)
    if shaft_lw:
        end = T.inverted().transform(base + u * 0.3 * length * px)
        ax.plot([tail[0], end[0]], [tail[1], end[1]], color=colour, lw=shaft_lw, zorder=zorder - 0.05,
                solid_capstyle='butt', path_effects=fs.halo(shaft_lw + halo_lw))
    ax.add_patch(Polygon(vd, closed=True, fc=fs.WHITE, ec=fs.WHITE, lw=halo_lw, joinstyle='round',
                         zorder=zorder - 0.3))         # under the curve it sits on: no gap at the base
    # fill only: a fill plus a thin edge stroke shows a hairline of the white underlay in some renderers
    ax.add_patch(Polygon(vd, closed=True, fc=colour, ec='none', lw=0.0, zorder=zorder))


def cut_contours(ax, cs, texts, pad_pt=1.6, step_px=0.5, min_cut_pt=1.5):
    """Remove the parts of the contour lines of `cs` that pass under the texts `texts` (their window
    extents padded by pad_pt points), as clabel(inline=True) does for the contour labels.  The lines are
    subdivided in display space (steps of step_px pixels) before masking, so the gaps follow the
    padded boxes closely.  A contour that only grazes a padded box (a cut shorter than min_cut_pt
    points, e.g. across a corner of the box, away from the glyphs) is left intact: such a cut shows
    as a small jog in the line, not as a gap around the text.  Returns the cuts made and the cuts
    skipped as lists of (contour level, length of the cut in points).  Call after the layout is final."""
    from matplotlib.path import Path
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    px = fig.dpi / 72.0
    boxes = [t.get_window_extent(rend).padded(pad_pt * px) for t in texts]
    T = ax.transData
    new_paths, made, skipped = [], [], []
    for level, path in zip(cs.levels, cs.get_paths()):
        verts, codes = path.vertices, path.codes
        if len(verts) == 0:
            new_paths.append(path)
            continue
        if codes is None:
            codes = np.full(len(verts), Path.LINETO)
            codes[0] = Path.MOVETO
        starts = list(np.flatnonzero(codes == Path.MOVETO)) + [len(verts)]
        out_v, out_c = [], []
        for s, e in zip(starts[:-1], starts[1:]):
            seg = verts[s:e]
            if len(seg) < 2:
                continue
            d = T.transform(seg)
            dense = [d[:1]]
            for a, b_ in zip(d[:-1], d[1:]):
                n = max(1, int(np.ceil(np.hypot(*(b_ - a)) / step_px)))
                tt = np.linspace(0, 1, n + 1)[1:, None]
                dense.append(a + (b_ - a) * tt)
            dense = np.vstack(dense)
            inside = np.zeros(len(dense), bool)
            for bx in boxes:
                inside |= ((dense[:, 0] > bx.x0) & (dense[:, 0] < bx.x1) &
                           (dense[:, 1] > bx.y0) & (dense[:, 1] < bx.y1))
            # length of each would-be cut: from the last kept point before it to the first kept point
            # after it (arc length); cuts shorter than min_cut_pt are not made
            arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(dense, axis=0).T))])
            edges = np.flatnonzero(np.diff(np.concatenate([[0], inside.astype(int), [0]])))
            for j0, j1 in zip(edges[::2], edges[1::2]):
                cut_len = (arc[min(j1, len(dense) - 1)] - arc[max(j0 - 1, 0)]) / px
                if cut_len < min_cut_pt:
                    inside[j0:j1] = False
                    skipped.append((float(level), round(float(cut_len), 2)))
                else:
                    made.append((float(level), round(float(cut_len), 2)))
            keep = ~inside
            # runs of consecutive kept points
            idx = np.flatnonzero(np.diff(np.concatenate([[0], keep.astype(int), [0]])))
            for i0, i1 in zip(idx[::2], idx[1::2]):
                if i1 - i0 < 2:
                    continue
                run = T.inverted().transform(dense[i0:i1])
                out_v.append(run)
                out_c.append(np.r_[Path.MOVETO, np.full(len(run) - 1, Path.LINETO)])
        if out_v:
            new_paths.append(Path(np.vstack(out_v), np.concatenate(out_c).astype(np.uint8)))
        else:
            new_paths.append(Path(np.zeros((0, 2))))
    cs.set_paths(new_paths)
    return made, skipped


def draw():
    import matplotlib.pyplot as plt
    from matplotlib.colors import PowerNorm

    cmap, hexes, gamut = build_cmap()
    lc = lightness_checks(cmap)
    assert gamut < 1e-9, gamut
    assert all(lc[k]['monotonic'] for k in ('normal', 'deutan', 'protan', 'tritan')), lc
    norm = PowerNorm(GAMMA, vmin=0.0, vmax=GMAX)

    m = fs.read_csv(os.path.join(DATA, 'map_G.csv'))
    b = fs.read_csv(os.path.join(DATA, 'one_percent_lines.csv'))
    rs, xs = np.unique(m['r']), np.unique(m['x'])
    G = m['G'].reshape(len(rs), len(xs))
    assert np.allclose(m['x'].reshape(len(rs), len(xs))[0], xs)
    assert np.allclose(m['r'].reshape(len(rs), len(xs))[:, 0], rs)
    X, Y = np.meshgrid(xs, rs)

    # ---- layout (inches) ----
    FW, FH = fs.W1, 2.30
    L0, B0, AW, AH = 0.45, 0.37, 2.42, 1.77
    fig = fs.figure(FW, FH)
    ax = fs.add_axes_in(fig, L0, B0, AW, AH)
    cax = fs.add_axes_in(fig, L0 + AW + 0.08, B0, 0.08, AH)

    pc = ax.pcolormesh(X, Y, G, cmap=cmap, norm=norm, shading='gouraud', rasterized=True, zorder=0)
    fs.log_axis(ax, 'x')
    ax.set_xlim(XLO, XHI)
    ax.set_ylim(0.0, 1.0)

    # ---- contours: white lines; labels dark on the light part, white on the dark ----
    cs = ax.contour(X, Y, G, levels=LEVELS, colors=fs.WHITE, linewidths=0.6, zorder=1)
    # labels on one row (r = 0.2) where the contours are steep; "0.1" exists only for r > 0.7, and "1"
    # goes where its contour is tilted
    lab_at = [(0.078, 0.80), (0.0905, 0.2), (0.218, 0.2), (1.71, 0.722), (2.5, 0.2), (10.6, 0.2),
              (45.0, 0.2)]
    texts = ax.clabel(cs, fmt='%g', fontsize=fs.FS_NOTE, inline=False, manual=lab_at)
    for t in texts:
        t.set_rotation(0)
        t.set_color(fs.on_map(cmap, float(t.get_text()), norm))
        t.set_zorder(1.5)

    # ---- 1% lines (dashed) ----
    low = b['r'] <= R_LINES_MAX + 1e-12
    for key in ('x_small', 'x_large'):
        ax.plot(b[key][low], b['r'][low], color=fs.INK, lw=0.75, ls=(0, (3.2, 2.0)), zorder=2,
                dash_capstyle='butt')

    # ---- overlays at fixed ell = 64 (black with a white halo; heads drawn as polygons) ----
    halo = fs.halo(2.6)
    xa0 = ELL * KS_MAX
    head_with_halo(ax, (xa0, R0), (X_TIP, R0), shaft_lw=1.2, zorder=5.2)

    # direct labels at the start (k_* = 0.4) of each overlay; white text on the dark part of the map
    tkw = dict(size=6.2, color=fs.WHITE, zorder=7)
    lab_a = ax.text(xa0 * 1.13, R0, 'annihilation', ha='left', va='center', **tkw)

    # ---- top labels: the three regimes, centred (log scale) on the x ranges at r = 0 ----
    xsm, xlg = float(b['x_small'][0]), float(b['x_large'][0])
    for xm, s in ((math.sqrt(XLO * xsm), 'unresolved'), (math.sqrt(xsm * xlg), 'crossover'),
                  (math.sqrt(xlg * XHI), 'resolved')):
        ax.text(xm, 1.0, s, transform=ax.get_xaxis_transform(), ha='center', va='bottom',
                size=fs.FS_NOTE, color=fs.INK)

    ax.set_xlabel(r'scaling variable, $x=\ell k_*$')
    ax.set_ylabel(r'Bloch-state overlap, $r$')
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    fs.clean_ticks(ax)
    for s in ax.spines.values():
        s.set_zorder(4)

    fs.colorbar(fig, pc, cax, label=r'$G_r(x)$', ticks=[0, 0.5, 1, 2, 3, 4, 5], label_loc='side',
                label_pad=2.0)
    # white contour lines must not run through the white overlay labels: cut them there (a contour that
    # only grazes the padded box of a label, over less than 1.5 pt, is not cut)
    cut_contours(ax, cs, list(texts) + [lab_a], pad_pt=2.2, min_cut_pt=0.0)
    os.makedirs(os.path.join(HERE, '..', 'figures'), exist_ok=True)
    fs.save(fig, os.path.join(HERE, '..', 'figures'), 'fig1')
    plt.close(fig)

if __name__ == '__main__':
    draw()
