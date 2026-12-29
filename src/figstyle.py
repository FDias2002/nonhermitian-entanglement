"""Shared figure style using Matplotlib's bundled DejaVu Sans font."""
import json
import math
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb

TEXT_FAMILY = "DejaVu Sans"


# =================================================================================================
# sizes (design at the final figure size: 1 pt in the script = 1 pt in the output)
# =================================================================================================
W1 = 3.4            # single column (revtex4-2 two-column \columnwidth = 246 pt = 3.40 in)
W2 = 7.0            # double column (\textwidth = 510 pt = 7.06 in)

FS_TICK = 6.6       # tick labels
FS_LABEL = 7.5      # axis labels, colorbar labels
FS_NOTE = 6.6       # direct labels, annotations, legends, inset labels
FS_TITLE = 7.5      # panel titles (Regular)
FS_PANEL = 9.5      # panel letters (SemiBold)
FS_MIN = 7.0        # nothing smaller than this in a figure (save() warns)

LW_AX = 0.6         # spines, ticks, colorbar outline
LW = 1.4            # main curves
LW_THIN = 0.9       # secondary curves, families of many curves, inset curves
LW_GUIDE = 0.6      # guides: asymptotes, reference lines, contours
MS = 4.2            # marker size (pt)
MEW = 0.9           # marker edge width (open markers)
TICK_MAJOR, TICK_MINOR = 3.0, 1.7   # tick lengths (pt), ticks point outward, bottom and left only
PANEL_WEIGHT = 'bold'               # bold weight for panel letters (DejaVu Sans has no semibold)

# =================================================================================================
# colours
# =================================================================================================
INK = '#1E1E1E'      # text, spines, black lines
MUTED = '#5A5A5A'    # secondary text
GUIDE = '#8C8C8C'    # guide lines (dashed asymptotes, reference values)
RULE = '#C9C9C9'     # separators between panels, light reference lines
FILL = '#F1F1F1'     # neutral background fills
WHITE = '#FFFFFF'

# --- the three merging outcomes (fixed meaning in all figures) ---
#   cool = annihilation, warm = coalescence at an exceptional point (EP).
OUTCOME = {'annihilation': '#19437B',      # navy
           'sqrt_ep': '#B24247',           # brick: coalescence at a square-root EP (flux)
           'linear_ep': '#E9A432'}         # amber: coalescence at a linear EP (no flux)
OUTCOME_ALIAS = {'A': 'annihilation', 'B': 'sqrt_ep', 'C': 'linear_ep'}
OUTCOME_NAME = {'annihilation': 'annihilation', 'sqrt_ep': 'square-root EP', 'linear_ep': 'linear EP'}
OUTCOME_MARKER = {'annihilation': 'o', 'sqrt_ep': 's', 'linear_ep': '^'}
OUTCOME_LS = {'annihilation': '-', 'sqrt_ep': (0, (4.0, 1.6)), 'linear_ep': (0, (1.0, 1.5))}


def _okey(key):
    return OUTCOME_ALIAS.get(key, key)


def outcome_color(key):
    return OUTCOME[_okey(key)]


def outcome_marker(key):
    return OUTCOME_MARKER[_okey(key)]


def outcome_ls(key):
    return OUTCOME_LS[_okey(key)]


# --- overlap r: indigo -> teal -> green ramp.  colour_r(r) maps r in [0, 1] linearly onto the ramp.
_RAMP = ['#393360', '#333C6E', '#26467B', '#065088', '#045989', '#00628C', '#016B8F', '#067492',
         '#057D95', '#058698', '#078F9A', '#02989C', '#03A29C', '#30AA9A', '#51B198', '#6BB797', '#82BE98']
R_MARKERS = {0.0: 'o', 0.1: 'p', 0.25: 's', 0.5: '^', 0.75: 'D', 0.9: 'v', 0.95: 'P', 0.99: 'X', 1.0: 'h'}
_R_MARKER_CYCLE = ('o', 's', '^', 'D', 'v', 'P', 'X', 'p')

# --- sequential map for G_r(x): cream -> apricot -> terracotta -> brick -> wine -> plum.
#     CIELAB lightness falls monotonically from 98.5 to 21 (also under protan/deutan/tritan
#     simulation), with stops equally spaced in colour difference.
_WARM = ['#FFFAF3', '#FCEEDE', '#F9E1C8', '#F7D2B2', '#F5C29C', '#EFAF86', '#E99C74', '#E08A65',
         '#D87858', '#CC6950', '#C15A49', '#B44E44', '#A34340', '#92373C', '#7F2F39', '#6A2835', '#55212F']
# --- diverging map (signed quantities): navy <- near-white -> brick red, neutral centre (no green tint)
_DIV = ['#00406A', '#015483', '#08679B', '#367DAD', '#5A93BC', '#7FABCB', '#A6C6DC', '#CFE1EC', '#F5F8FA',
        '#F4E3D4', '#F0CBB2', '#E5AD8F', '#DB8F72', '#D1725A', '#B95B4B', '#A1453D', '#872C2D']

CMAP_G = LinearSegmentedColormap.from_list('idp_warm', _WARM, N=512)
CMAP_DIV = LinearSegmentedColormap.from_list('idp_div', _DIV, N=512)
CMAP_R = LinearSegmentedColormap.from_list('idp_r', _RAMP, N=512)
for _cm in (CMAP_G, CMAP_DIV, CMAP_R):
    for _c in (_cm, _cm.reversed()):
        try:
            mpl.colormaps.register(_c, force=True)
        except Exception:
            pass


def colour_r(r, lo=0.0, hi=1.0):
    """Colour of the overlap r (r in [lo, hi] mapped linearly onto the ramp)."""
    return to_hex(CMAP_R(float(np.clip((r - lo) / (hi - lo), 0.0, 1.0))))


color_r = colour_r


def colours_r(values, by='value'):
    """Colours of several overlaps.  by='value': colour_r(r);  by='rank': equally spaced on the ramp
    (use it when two values are close, e.g. r = 0.9 and 0.95)."""
    values = list(values)
    if by == 'rank':
        n = max(len(values) - 1, 1)
        order = np.argsort(values)
        out = [None] * len(values)
        for k, i in enumerate(order):
            out[i] = to_hex(CMAP_R(k / n))
        return out
    return [colour_r(v) for v in values]


def marker_r(r):
    for v, mk in R_MARKERS.items():
        if abs(float(r) - v) < 1e-9:
            return mk
    return _R_MARKER_CYCLE[int(round(float(r) * 1000)) % len(_R_MARKER_CYCLE)]


def label_r(r, name='r'):
    return r'$%s=%g$' % (name, r)


# --- schematic colours ---
SKETCH = dict(site='#5D6470',      # lossless sites (slate grey spheres)
              lossy='#B9A3CF',     # lossy sites (pastel violet spheres)
              loss='#7E57A0',      # emission / loss: wavy arrows, loss rates (violet)
              bond=INK,            # hoppings
              weak=MUTED,          # weaker or complex hoppings
              drive='#3F8F8A')     # coherent drive or coupling arrows (teal grey)


# --- colour arithmetic --------------------------------------------------------------------------
def tint(c, w):
    """c mixed with white: w = 0 gives c, w = 1 gives white (pastel fills: w = 0.75-0.85)."""
    a = np.array(to_rgb(c))
    return to_hex(a + (1.0 - a) * w)


def shade(c, k):
    """c mixed with black: k = 0 gives c, k = 1 gives black."""
    return to_hex(np.array(to_rgb(c)) * (1.0 - k))


def _srgb_to_lin(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _lin_to_srgb(c):
    c = np.clip(np.asarray(c, float), 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


_M_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750],
                   [0.0193339, 0.1191920, 0.9503041]])
_WHITE_XYZ = np.array([0.95047, 1.0, 1.08883])


def rgb_to_lab(rgb):
    xyz = _srgb_to_lin(rgb) @ _M_XYZ.T / _WHITE_XYZ
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def lab_to_rgb(lab):
    lab = np.asarray(lab, float)
    fy = (lab[..., 0] + 16) / 116
    f = np.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], -1)
    xyz = np.where(f > 6 / 29, f ** 3, 3 * (6 / 29) ** 2 * (f - 4 / 29)) * _WHITE_XYZ
    return _lin_to_srgb(xyz @ np.linalg.inv(_M_XYZ).T)


def lightness(c):
    return float(rgb_to_lab(np.array(to_rgb(c)))[0])


def ink_of(c, lmax=50.0):
    """Colour for text written in the colour c on white: c itself if its CIELAB lightness is at most
    lmax, otherwise c darkened to lightness lmax (same a*, b*).  Used for direct labels."""
    lab = rgb_to_lab(np.array(to_rgb(c)))
    if lab[0] <= lmax:
        return to_hex(to_rgb(c))
    lab = lab.copy()
    lab[0] = lmax
    return to_hex(np.clip(lab_to_rgb(lab), 0, 1))


def on_map(cmap, value, norm=None, threshold=58.0):
    """INK or WHITE, whichever reads better on cmap(norm(value))."""
    v = norm(value) if norm is not None else value
    return INK if lightness(cmap(float(v))) > threshold else WHITE


# =================================================================================================
# rcParams
# =================================================================================================
def setup(**overrides):
    """Apply the default rcParams (called at import; call again to reset after local changes)."""
    rc = {
        'font.family': [TEXT_FAMILY],
        'font.weight': 'normal',
        'font.size': FS_LABEL,
        'text.color': INK,
        'mathtext.fontset': 'dejavusans',
        'mathtext.default': 'it',
        'axes.unicode_minus': True,
        'axes.formatter.use_mathtext': False,
        'axes.labelsize': FS_LABEL,
        'axes.labelweight': 'normal',
        'axes.labelcolor': INK,
        'axes.labelpad': 2.5,
        'axes.titlesize': FS_TITLE,
        'axes.titleweight': 'normal',
        'axes.titlelocation': 'left',
        'axes.titlepad': 4.0,
        'axes.titlecolor': INK,
        'axes.linewidth': LW_AX,
        'axes.edgecolor': INK,
        'axes.facecolor': WHITE,
        'axes.grid': False,
        'axes.xmargin': 0.0,
        'axes.ymargin': 0.05,
        'axes.prop_cycle': mpl.cycler(color=[OUTCOME['annihilation'], OUTCOME['sqrt_ep'],
                                             OUTCOME['linear_ep'], _RAMP[8], MUTED]),
        'xtick.labelsize': FS_TICK, 'ytick.labelsize': FS_TICK,
        'xtick.color': INK, 'ytick.color': INK,
        'xtick.direction': 'out', 'ytick.direction': 'out',
        'xtick.top': False, 'ytick.right': False, 'xtick.bottom': True, 'ytick.left': True,
        'xtick.major.size': TICK_MAJOR, 'ytick.major.size': TICK_MAJOR,
        'xtick.minor.size': TICK_MINOR, 'ytick.minor.size': TICK_MINOR,
        'xtick.major.width': LW_AX, 'ytick.major.width': LW_AX,
        'xtick.minor.width': 0.45, 'ytick.minor.width': 0.45,
        'xtick.major.pad': 2.2, 'ytick.major.pad': 2.2,
        'xtick.minor.visible': False, 'ytick.minor.visible': False,
        'lines.linewidth': LW,
        'lines.markersize': MS,
        'lines.markeredgewidth': MEW,
        'lines.solid_capstyle': 'round',
        'lines.solid_joinstyle': 'round',
        'patch.linewidth': 0.6,
        'hatch.linewidth': 0.5,
        'legend.frameon': False,
        'legend.fontsize': FS_NOTE,
        'legend.title_fontsize': FS_NOTE,
        'legend.handlelength': 1.8,
        'legend.handletextpad': 0.5,
        'legend.borderaxespad': 0.4,
        'legend.borderpad': 0.2,
        'legend.labelspacing': 0.3,
        'legend.columnspacing': 1.2,
        'image.cmap': 'idp_warm',
        'pcolor.shading': 'auto',
        'contour.linewidth': LW_GUIDE,
        'contour.negative_linestyle': 'solid',
        'grid.color': RULE,
        'grid.linewidth': 0.4,
        'errorbar.capsize': 1.5,
        'scatter.edgecolors': 'face',
        'figure.facecolor': WHITE,
        'figure.dpi': 150,
        'savefig.facecolor': WHITE,
        'savefig.dpi': 300,
        'savefig.bbox': 'standard',
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'svg.fonttype': 'none',
    }
    rc.update(overrides)
    mpl.rcParams.update({k: v for k, v in rc.items() if k in mpl.rcParams})


# =================================================================================================
# figure and axes helpers
# =================================================================================================
def figure(width=W1, height=2.4, **kw):
    """A figure at its final size (inches).  Place axes with add_axes_in (no tight bbox)."""
    return plt.figure(figsize=(width, height), **kw)


def add_axes_in(fig, left, bottom, width, height, **kw):
    """Axes placed by its frame in inches (left, bottom, width, height) from the figure's lower left."""
    W, H = fig.get_size_inches()
    return fig.add_axes([left / W, bottom / H, width / W, height / H], **kw)


def style_axes(ax, box=True, minor=False):
    """Thin full box in INK, outward ticks on the bottom and left only."""
    for s in ax.spines.values():
        s.set_linewidth(LW_AX)
        s.set_color(INK)
    if not box:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    ax.tick_params(which='both', direction='out', top=False, right=False, color=INK)
    if minor:
        ax.minorticks_on()


def plain_log_formatter(vmin=1e-3, vmax=1e3):
    """Labels 0.01, 0.1, 1, 10, 100 for decades in [vmin, vmax], 10^n outside."""
    def fmt(v, pos=None):
        if v <= 0:
            return ''
        e = math.log10(v)
        if abs(e - round(e)) > 1e-6:
            return ''
        e = int(round(e))
        if vmin <= v <= vmax:
            return ('%.*f' % (max(-e, 0), v)) if e < 0 else '%d' % round(v)
        return r'$10^{%d}$' % e
    return mpl.ticker.FuncFormatter(fmt)


def log_axis(ax, which='x', plain=True, minor=True, vmin=1e-3, vmax=1e3):
    """Log scale with ticks at decades (labels 0.1, 1, 10 if plain) and unlabeled minor ticks."""
    axis = ax.xaxis if which == 'x' else ax.yaxis
    (ax.set_xscale if which == 'x' else ax.set_yscale)('log')
    axis.set_major_locator(mpl.ticker.LogLocator(base=10, numticks=12))
    if plain:
        axis.set_major_formatter(plain_log_formatter(vmin, vmax))
    if minor:
        axis.set_minor_locator(mpl.ticker.LogLocator(base=10, subs=np.arange(2, 10), numticks=12))
        axis.set_minor_formatter(mpl.ticker.NullFormatter())
    else:
        axis.set_minor_locator(mpl.ticker.NullLocator())


def halo(width=2.4, color=WHITE):
    """Path effect: a white outline behind a line or a text (curves or labels on top of maps)."""
    return [patheffects.withStroke(linewidth=width, foreground=color)]


def panel_label(ax, letter, title=None, loc='outside', dx=None, dy=None, x_in=None, y_in=None,
                size=FS_PANEL, title_size=FS_TITLE, weight=None, color=INK, gap=4.0, zorder=20):
    """Panel letter '(a)' in SemiBold, optionally followed by a short panel title.

    loc='outside': above the top-left corner of the frame (offset dx, dy in points; default dx = -26,
                   so that the letter sits above the tick labels; dy = 5);
    loc='inside':  inside the frame, top-left (dx = 5, dy = -5);
    x_in, y_in:    position of the lower-left corner of the label in inches from the lower-left corner
                   of the figure (use the same x_in for a column and the same y_in for a row of panels,
                   so that the letters line up exactly); each one replaces the axes-relative position.
    """
    from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea
    weight = weight or PANEL_WEIGHT
    parts = [TextArea('(%s)' % letter, textprops=dict(size=size, weight=weight, color=color))]
    if title:
        parts.append(TextArea(title, textprops=dict(size=title_size, weight='normal', color=color)))
    box = HPacker(children=parts, align='baseline', pad=0, sep=gap)
    if loc == 'inside':
        off = [5.0 if dx is None else dx, -5.0 if dy is None else dy]
        align = (0.0, 1.0)
    else:
        off = [-26.0 if dx is None else dx, 5.0 if dy is None else dy]
        align = (0.0, 0.0)
    xc, yc, xy = 'axes fraction', 'axes fraction', [0.0, 1.0]
    if x_in is not None:
        xc, xy[0], off[0] = ax.figure.dpi_scale_trans, x_in, 0.0 if dx is None else dx
    if y_in is not None:
        yc, xy[1], off[1] = ax.figure.dpi_scale_trans, y_in, 0.0 if dy is None else dy
        align = (0.0, 0.0)
    ab = AnnotationBbox(box, tuple(xy), xycoords=(xc, yc), xybox=tuple(off), boxcoords='offset points',
                        box_alignment=align, frameon=False, pad=0.0, annotation_clip=False, zorder=zorder)
    ax.add_artist(ab)
    return ab


def tick_formatter():
    """Linear-axis tick labels without trailing zeros (0, 0.5, 1 rather than 0.0, 0.5, 1.0)."""
    def fmt(v, pos=None):
        s = '%.6g' % v
        if s in ('-0', '0'):
            return '0'
        return s.replace('-', '−')
    return mpl.ticker.FuncFormatter(fmt)


def clean_ticks(ax, which='xy'):
    """Apply tick_formatter to the linear axes among 'x', 'y' (log axes are left alone)."""
    for w in which:
        axis = ax.xaxis if w == 'x' else ax.yaxis
        if axis.get_scale() == 'linear':
            axis.set_major_formatter(tick_formatter())


def direct_label(ax, x, y, text, color=INK, dx=3.0, dy=0.0, ha='left', va='center', size=FS_NOTE,
                 halo_width=None, rotation=0.0, coords='data', **kw):
    """Label written next to a curve, in the curve's colour (darkened by ink_of if light).
    (x, y) in `coords` ('data' or 'axes fraction'); (dx, dy) offset in points."""
    kw.setdefault('zorder', 6)
    t = ax.annotate(text, xy=(x, y), xycoords=coords, xytext=(dx, dy), textcoords='offset points',
                    ha=ha, va=va, size=size, color=ink_of(color), rotation=rotation,
                    annotation_clip=False, **kw)
    if halo_width:
        t.set_path_effects(halo(halo_width))
    return t


def label_line(ax, x, y, at, text, color=INK, offset=3.0, side='above', size=FS_NOTE, halo_width=2.4,
               **kw):
    """Label a curve (arrays x, y) at abscissa `at`, rotated along the curve and shifted by `offset`
    points along its normal (side='above' or 'below').  Call it after the axes limits, scales and
    position are final (the angle is computed on screen)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    order = np.argsort(x)
    x, y = x[order], y[order]
    tx = ax.xaxis.get_transform()
    u = tx.transform(x.reshape(-1, 1)).ravel()
    ua = tx.transform(np.array([[at]])).ravel()[0]
    ya = float(np.interp(ua, u, y))
    i = int(np.clip(np.searchsorted(u, ua), 1, len(u) - 1))
    p = ax.transData.transform(np.array([[x[i - 1], y[i - 1]], [x[i], y[i]]]))
    ang = math.degrees(math.atan2(p[1, 1] - p[0, 1], p[1, 0] - p[0, 0]))
    if ang > 90:
        ang -= 180
    if ang < -90:
        ang += 180
    nrm = np.array([-math.sin(math.radians(ang)), math.cos(math.radians(ang))])
    if side == 'below':
        nrm = -nrm
    kw.setdefault('zorder', 6)
    t = ax.annotate(text, xy=(at, ya), xycoords='data', xytext=tuple(offset * nrm),
                    textcoords='offset points', ha='center', va='bottom' if side == 'above' else 'top',
                    rotation=ang, rotation_mode='anchor', size=size, color=ink_of(color),
                    annotation_clip=False, **kw)
    if halo_width:
        t.set_path_effects(halo(halo_width))
    return t


def plot_marked(ax, x, y, color, marker='o', n=7, phase=0.0, open_marker=True, lw=LW, ls='-', ms=MS,
                label=None, zorder=3, xlim=None, **kw):
    """Curve with markers at n positions equally spaced along x (in the axis scale, log or linear),
    shifted by phase (fraction of the spacing).  Give overlapping curves different markers and phases
    so that the reader sees where they overlap.  Set the x scale and limits before calling.
    Returns (line, markers, legend handle)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    line, = ax.plot(x, y, color=color, lw=lw, ls=ls, zorder=zorder, **kw)
    tx = ax.xaxis.get_transform()
    ok = np.isfinite(x) & np.isfinite(y)
    xs, ys = x[ok], y[ok]
    order = np.argsort(xs)
    xs, ys = xs[order], ys[order]
    u = tx.transform(xs.reshape(-1, 1)).ravel()
    lo, hi = xlim if xlim is not None else ax.get_xlim()
    ulo, uhi = (tx.transform(np.array([[lo], [hi]])).ravel())
    ulo, uhi = max(min(ulo, uhi), u.min()), min(max(ulo, uhi), u.max())
    um = ulo + (np.arange(n) + 0.5 + phase) * (uhi - ulo) / n
    um = um[(um >= ulo) & (um <= uhi)]
    ym = np.interp(um, u, ys)
    xm = tx.inverted().transform(um.reshape(-1, 1)).ravel()
    mfc = WHITE if open_marker else color
    mk, = ax.plot(xm, ym, ls='none', marker=marker, ms=ms, mfc=mfc, mec=color, mew=MEW, zorder=zorder + 0.1)
    handle = mpl.lines.Line2D([], [], color=color, lw=lw, ls=ls, marker=marker, ms=ms, mfc=mfc, mec=color,
                              mew=MEW, label=label)
    return line, mk, handle


def colorbar(fig, mappable, cax, label=None, orientation='vertical', ticks=None, fmt=None, label_pad=3.0,
             label_loc='top'):
    """Thin colour bar (draw cax about 0.07-0.09 in wide), outward ticks.  label_loc='top': short label
    (a symbol such as $G_r(x)$) written horizontally above a vertical bar; 'side': along the bar."""
    cb = fig.colorbar(mappable, cax=cax, orientation=orientation, ticks=ticks,
                      format=fmt if fmt is not None else tick_formatter())
    cb.outline.set_linewidth(LW_AX)
    cb.outline.set_edgecolor(INK)
    cax.tick_params(which='both', length=2.2, width=LW_AX, direction='out', labelsize=FS_TICK, pad=2.0)
    cax.minorticks_off()
    if label:
        if label_loc == 'top' and orientation == 'vertical':
            cax.set_title(label, size=FS_LABEL, pad=4.0, loc='center', weight='light')
        else:
            cb.set_label(label, size=FS_LABEL, labelpad=label_pad)
    try:
        cb.solids.set_edgecolor('face')
    except Exception:
        pass
    return cb


def contour_lines(ax, X, Y, Z, levels, cmap=None, norm=None, lw=LW_GUIDE, labels=True, fmt='%g',
                  label_size=FS_NOTE, threshold=58.0, label_at=None, upright=True, **kw):
    """Contours of a map drawn in INK where the map is light and in white where it is dark.
    label_at: list of (x, y) data points; each label goes on the contour nearest to its point
    (e.g. all labels along one row of the map).  upright: labels horizontal (easier to read)."""
    cmap = cmap or CMAP_G
    cols = [on_map(cmap, lv, norm, threshold) for lv in levels]
    cs = ax.contour(X, Y, Z, levels=levels, colors=cols, linewidths=lw, **kw)
    if labels:
        texts = ax.clabel(cs, fmt=fmt, fontsize=label_size, inline=True, inline_spacing=2.5,
                          manual=label_at if label_at is not None else False)
        if upright:
            for t in texts:
                t.set_rotation(0)
    return cs


def pill_box(fc, pad=0.25, alpha=1.0, ec='none', lw=0.0, rounding=0.6):
    """bbox dict for a rounded 'pill' behind a label (pastel fill, no frame)."""
    return dict(boxstyle='round,pad=%g,rounding_size=%g' % (pad, rounding), fc=fc, ec=ec, lw=lw, alpha=alpha)


def pill(ax, xy, text, color, w=0.8, size=FS_NOTE, text_color=INK, pad=0.3, coords='data', **kw):
    """Text on a rounded pastel pill (fill = tint(color, w)), as in schematic figures."""
    kw.setdefault('zorder', 7)
    return ax.annotate(text, xy=xy, xycoords=coords, ha=kw.pop('ha', 'center'), va=kw.pop('va', 'center'),
                       size=size, color=text_color, bbox=pill_box(tint(color, w), pad=pad),
                       annotation_clip=False, **kw)


# =================================================================================================
# schematic helpers (use them on an axes with ax.set_aspect('equal') and ax.axis('off'))
# =================================================================================================
def soft_shadow(ax, xy, width, height, color=INK, alpha=0.30, n=9, zorder=1):
    """Soft elliptic shadow (stack of transparent ellipses, vector output)."""
    from matplotlib.patches import Ellipse
    a = 1.0 - (1.0 - alpha) ** (1.0 / n)
    for i in range(n):
        f = 1.0 - 0.6 * i / max(n - 1, 1)
        ax.add_patch(Ellipse(xy, width * f, height * f, fc=color, ec='none', alpha=a, zorder=zorder))


def sphere(ax, xy, radius, color, highlight=(-0.38, 0.42), n=26, shadow=True, edge=None, edge_lw=0.6,
           zorder=3):
    """Shaded sphere: concentric discs from a darker rim to a light highlight (upper left), with a soft
    shadow below.  Vector output (n discs)."""
    from matplotlib.patches import Circle
    x, y = xy
    base = np.array(to_rgb(color))
    dark = base * 0.62
    light = base + (1.0 - base) * 0.72
    hx, hy = highlight[0] * radius, highlight[1] * radius
    if shadow:
        soft_shadow(ax, (x + 0.10 * radius, y - 0.98 * radius), 1.75 * radius, 0.42 * radius,
                    zorder=zorder - 0.5)
    for i in range(n):
        f = i / (n - 1)                                  # 0: rim, 1: highlight
        rad = radius * (1.0 - 0.9 * f)
        s = 1.0 - rad / radius
        if f < 0.45:
            g = (f / 0.45) ** 0.8
            c = dark + (base - dark) * g
        else:
            g = ((f - 0.45) / 0.55) ** 1.4
            c = base + (light - base) * g
        ax.add_patch(Circle((x + s * hx, y + s * hy), rad, fc=np.clip(c, 0, 1), ec='none', lw=0,
                            zorder=zorder))
    if edge:
        ax.add_patch(Circle((x, y), radius, fc='none', ec=edge, lw=edge_lw, zorder=zorder + 0.01))


def bond(ax, p0, p1, color=INK, lw=1.1, ls='-', zorder=2):
    return ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=color, lw=lw, ls=ls, zorder=zorder,
                   solid_capstyle='round')[0]


def _head(ax, tip, u, length, width, color, zorder):
    from matplotlib.patches import Polygon
    u = np.asarray(u, float) / np.hypot(*u)
    n = np.array([-u[1], u[0]])
    tip = np.asarray(tip, float)
    base = tip - u * length
    ax.add_patch(Polygon([tip, base + n * width / 2, base + u * 0.25 * length, base - n * width / 2],
                         closed=True, fc=color, ec=color, lw=0.3, zorder=zorder, joinstyle='miter'))


def wavy_arrow(ax, p0, p1, color=None, amp=None, waves=3.0, lw=1.0, head=None, zorder=4):
    """Wavy arrow from p0 to p1 (emission, loss), in data units of an equal-aspect axes.

    The wave ends on the axis at the base of the head, arriving tangentially (use a half-integer or
    integer number of waves), and a short straight piece joins it to the notch of the head: no lobe
    of the wave overlaps the head.
    """
    color = color or SKETCH['loss']
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    L = float(np.hypot(*d))
    u = d / L
    n = np.array([-u[1], u[0]])
    head = head or 0.24 * L
    amp = amp if amp is not None else 0.09 * L
    Lw = L - head                     # end of the wave: base of the head
    Ln = L - 0.75 * head              # notch of the head (see _head)
    t = np.linspace(0, 1, 240)
    env = np.clip(t / 0.08, 0, 1) * np.clip((1 - t) / 0.16, 0, 1)
    pts = p0 + np.outer(t * Lw, u) + np.outer(amp * np.sin(2 * np.pi * waves * t) * env, n)
    pts = np.vstack([pts, p0 + Ln * u])
    ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, solid_capstyle='round', zorder=zorder)
    _head(ax, p1, u, head, 0.62 * head, color, zorder)


def arrow(ax, p0, p1, color=INK, lw=1.0, curve=0.0, both=False, head_length=4.5, head_width=2.6,
          shrink=0.0, ls='-', zorder=4):
    """Straight (curve=0) or arc arrow (curve = arc3 rad) with a filled triangular head (sizes in pt)."""
    from matplotlib.patches import FancyArrowPatch
    style = ('<|-|>' if both else '-|>') + ',head_length=%g,head_width=%g' % (head_length / 10.0,
                                                                             head_width / 10.0)
    a = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=10, connectionstyle='arc3,rad=%g' % curve,
                        color=color, lw=lw, ls=ls, shrinkA=shrink, shrinkB=shrink, zorder=zorder,
                        joinstyle='miter', capstyle='butt')
    ax.add_patch(a)
    return a


def separator(fig, x_in, y0_in, y1_in, color=RULE, lw=0.6):
    """Thin vertical rule between panels (figure inches)."""
    W, H = fig.get_size_inches()
    line = mpl.lines.Line2D([x_in / W, x_in / W], [y0_in / H, y1_in / H], transform=fig.transFigure,
                            color=color, lw=lw)
    fig.add_artist(line)
    return line


# =================================================================================================
# output
# =================================================================================================
def save(fig, here, name, png_dpi=300, pdf_dpi=600):
    """Write <here>/<name>.pdf (vector; TrueType subsets; rasterized artists at pdf_dpi)
    and <here>/<name>.png (png_dpi)."""
    pdf = os.path.join(here, name + '.pdf')
    png = os.path.join(here, name + '.png')
    fig.savefig(pdf, dpi=pdf_dpi)
    fig.savefig(png, dpi=png_dpi)
    w, h = fig.get_size_inches()
    print('saved %s (.pdf, .png), %.3f x %.3f in' % (os.path.join(here, name), w, h))
    return pdf, png


# =================================================================================================
# data files
# =================================================================================================
def write_csv(path, header_lines, colnames, cols, fmt='%.10g'):
    """CSV with '#' comment lines (meaning of the columns, parameters, provenance) and a column row."""
    arr = np.column_stack(cols)
    with open(path, 'w') as f:
        for line in header_lines:
            f.write('# ' + line + '\n')
        f.write(','.join(colnames) + '\n')
        np.savetxt(f, arr, delimiter=',', fmt=fmt)


def read_csv(path):
    """Inverse of write_csv: dict column name -> array."""
    with open(path) as f:
        lines = [l for l in f if not l.startswith('#')]
    names = lines[0].strip().split(',')
    arr = np.atleast_2d(np.loadtxt(lines[1:], delimiter=','))
    return {n: arr[:, i] for i, n in enumerate(names)}


def write_json(path, obj):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=1)


def read_json(path):
    with open(path) as f:
        return json.load(f)


setup()
