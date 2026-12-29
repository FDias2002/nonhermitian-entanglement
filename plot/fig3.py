"""Figure 3: entropy collapse, residual scaling and the logarithmic coefficient.

Data are read from data/fig3/. Parameters: J = Omega = 1, eta = 1/2, theta = pi/2,
Delta = -2J cos k_*, kappa = sqrt(5) r0.
"""
import math
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
sys.path.insert(0, HERE)
import figstyle as fs    # noqa: E402
import collapse as c5   # noqa: E402

NAME = 'fig3_collapse'
DATA = os.path.join(HERE, '..', 'data', 'fig3')
R0S, ELL_A, R0_B, ELL_B, ELL_LINE, XLIM = c5.R0S, c5.ELL_A, c5.R0_B, c5.ELL_B, c5.ELL_LINE, c5.XLIM
H = 2.10
BOT, HGT = 0.42, 1.35
XA, WA = 0.45, 2.25
XB, WB = 3.52, 1.44
XC, WC = 5.50, 1.44
Q_MAX, K_MAX, K_EDGE = 0.2, 0.4, 0.43
ELL_SMALL, ELL_LARGE = 64, 2048


def draw():
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    P = fs.read_csv(os.path.join(DATA, 'points.csv'))
    C = fs.read_csv(os.path.join(DATA, 'curves.csv'))
    F = fs.read_csv(os.path.join(DATA, 'finite_size.csv'))
    Lm = fs.read_csv(os.path.join(DATA, 'limit.csv'))
    meta = fs.read_json(os.path.join(DATA, 'meta.json'))
    fig = fs.figure(fs.W2, H)
    axa = fs.add_axes_in(fig, XA, BOT, WA, HGT)
    axb = fs.add_axes_in(fig, XB, BOT, WB, HGT)
    axc = fs.add_axes_in(fig, XC, BOT, WC, HGT)
    YL = BOT + HGT + 0.10

    def sel(r0, ell):
        return (np.abs(P['r0'] - r0) < 1e-9) & (P['ell'] == ell)

    # ------------------------------------------------------------------ (a) collapse
    fs.log_axis(axa, 'x')
    axa.set_xlim(*XLIM)
    axa.set_ylim(*c5.YLIM_A)
    mc = (C['x'] >= XLIM[0]) & (C['x'] <= XLIM[1])
    for r0 in R0S:
        col = fs.colour_r(r0)
        axa.plot(C['x'][mc], C['G_r0_%g' % r0][mc], color=col, lw=fs.LW_THIN, zorder=2)
        for ell in ELL_A:
            m = sel(r0, ell) & (P['in_panel_a'] > 0)
            c5._mk(axa, P['x'][m], P['dS'][m], col, ell)
    axa.set_yticks([0, 1, 2, 3, 4])
    fs.clean_ticks(axa, 'y')
    axa.set_ylabel(r'entropy difference, $\delta S$')
    axa.set_xlabel(r'scaling variable, $x=\ell k_*$')
    yr = [float(np.interp(np.log(XLIM[1]), np.log(C['x']), C['G_r0_%g' % r0])) for r0 in R0S]
    pts_per_unit = HGT * 72.0 / (axa.get_ylim()[1] - axa.get_ylim()[0])
    ylab = c5._spread(yr, 8.2 / pts_per_unit)
    for r0, y in zip(R0S, ylab):
        axa.annotate('%g' % r0, xy=(1.0, y), xycoords=('axes fraction', 'data'), xytext=(4.0, 0.0),
                     textcoords='offset points', ha='left', va='center', size=fs.FS_NOTE,
                     color=fs.ink_of(fs.colour_r(r0)), annotation_clip=False)
    axa.annotate(r'$r_0$', xy=(1.0, ylab[0]), xycoords=('axes fraction', 'data'), xytext=(4.0, 9.5),
                 textcoords='offset points', ha='left', va='center', size=fs.FS_NOTE, color=fs.INK,
                 annotation_clip=False)
    hl = [c5._handle(fs.INK, 1024), c5._handle(fs.INK, 2048), Line2D([], [], color=fs.INK, lw=fs.LW_THIN)]
    axa.legend(hl, [r'$\ell=1024$', r'$\ell=2048$', r'$G_{r_0}(x)$'], loc='upper left', handlelength=1.3,
               borderaxespad=0.5, labelspacing=0.35)
    fs.panel_label(axa, 'a', title='Data collapse', x_in=0.05, y_in=YL)

    # ------------------------------------------------------------------ (b) residual
    fs.log_axis(axb, 'x')
    axb.set_xlim(*XLIM)
    col = fs.colour_r(R0_B)
    m = sel(R0_B, ELL_LINE) & (P['in_panel_b'] > 0)
    o = np.argsort(P['x'][m])
    axb.plot(P['x'][m][o], P['a'][m][o], color=col, lw=fs.LW_GUIDE, zorder=3)
    for ell in ELL_B:
        m = sel(R0_B, ell) & (P['in_panel_b'] > 0)
        c5._mk(axb, P['x'][m], P['a'][m], col, ell)
    axb.set_ylim(-3.55, -0.55)
    axb.set_yticks([-3, -2, -1])
    fs.clean_ticks(axb, 'y')
    axb.set_ylabel(r'$(\delta S-G_{r_0})/k_*$')
    axb.set_xlabel(r'$x=\ell k_*$')
    order = c5._row_major(list(ELL_B), 2)
    hb_ = [c5._handle(col, ell, line=(ell == ELL_LINE)) for ell in order]
    axb.legend(hb_, [r'$%d$' % ell for ell in order], loc='lower center', ncol=2, handlelength=1.3,
               columnspacing=0.9, borderaxespad=0.35, labelspacing=0.3, alignment='left',
               title=r'$r_0=%g$, $\ell=$' % R0_B, title_fontsize=fs.FS_NOTE)
    fs.panel_label(axb, 'b', title='Residual', x_in=XB - 0.50, y_in=YL)

    # ------------------------------------------------------------------ (c) coefficient across the merging point
    ax = axc
    colA = fs.outcome_color('annihilation')
    lim = fs.tint(colA, 0.62)
    XLc = (-Q_MAX - 0.022, K_EDGE)
    ax.set_xlim(*XLc)
    ax.set_ylim(-0.035, 0.665)
    ax.axvline(0.0, color=fs.GUIDE, lw=fs.LW_GUIDE, ls=(0, (3.0, 2.0)), zorder=0)
    k, z = Lm['kstar'], Lm['zeta_sum_ann']
    ax.plot(np.concatenate([[0.0], k]), np.concatenate([[z[0]], z]), color=lim, lw=3.2, solid_capstyle='butt', zorder=1)
    ax.plot([XLc[0], 0.0], [0.0, 0.0], color=lim, lw=3.2, solid_capstyle='butt', zorder=1)
    # scaling prediction at ell = 64: [G(2x) - G(x)]/ln 2, x = 64 k_*
    xg, Gg = C['x'], C['G_r0_%g' % R0_B]
    ks = np.linspace(0.03 / ELL_SMALL * 1.001, K_EDGE, 400)
    ks = ks[2 * ELL_SMALL * ks <= xg.max()]
    Gi = lambda x: np.interp(np.log(x), np.log(xg), Gg)
    pred = (Gi(2 * ELL_SMALL * ks) - Gi(ELL_SMALL * ks)) / math.log(2.0)
    ax.plot(np.concatenate([[0.0], ks]), np.concatenate([[0.0], pred]), color=fs.ink_of(colA),
            lw=fs.LW_THIN, zorder=4)
    for l, ms, fill in ((ELL_SMALL, 5.0, False), (ELL_LARGE, 2.5, True)):
        m = (F['path'] == 0) & (F['ell'] == l) & (F['abscissa'] >= XLc[0]) & (F['abscissa'] <= K_MAX + 1e-9)
        x, y = F['abscissa'][m], F['b_ell'][m]
        if fill:
            ax.plot(x, y, ls='none', marker='o', ms=ms, mfc=colA, mec=colA, mew=0.0, zorder=6)
        else:
            ax.plot(x, y, ls='none', marker='o', ms=ms, mfc=fs.WHITE, mec=colA, mew=fs.MEW, zorder=5)
    xt = [-0.2, 0, 0.2, 0.4]
    ax.set_xticks(xt)
    ax.set_xticklabels(['%g' % abs(v) for v in xt])
    ax.set_yticks([0, 0.2, 0.4, 0.6])
    fs.clean_ticks(ax, 'y')
    ax.set_ylabel(r'coefficient of $\ln\ell$')
    tr = ax.get_xaxis_transform()
    lab_y = -0.215 / HGT
    ax.text(XLc[1] / 2, lab_y, r'$k_*$', transform=tr, ha='center', va='top', size=fs.FS_LABEL)
    ax.text(XLc[0] / 2, lab_y, r'$q$', transform=tr, ha='center', va='top', size=fs.FS_LABEL)
    ax.text(XLc[0] / 2, 0.06, 'imaginary\ngap', ha='center', va='bottom', size=fs.FS_NOTE, color=fs.MUTED,
            linespacing=1.15)
    ax.text(-0.012, meta['two_zeta_r0'], r'$2\zeta(r_0)$', ha='right', va='center', size=fs.FS_NOTE,
            color=fs.ink_of(colA))
    hk = [Line2D([], [], color=lim, lw=3.2, solid_capstyle='butt'),
          Line2D([], [], ls='none', marker='o', ms=5.0, mfc=fs.WHITE, mec=colA, mew=fs.MEW),
          Line2D([], [], ls='none', marker='o', ms=2.5, mfc=colA, mec=colA, mew=0.0),
          Line2D([], [], color=fs.ink_of(colA), lw=fs.LW_THIN)]
    lg = ax.legend(hk, [r'$\ell\to\infty$', r'$\ell=%d$' % ELL_SMALL, r'$\ell=%d$' % ELL_LARGE,
                        r'from $G_{r_0}$'], loc='center right', bbox_to_anchor=(1.0, 0.36),
                   handlelength=1.5, labelspacing=0.25)
    lg.set_zorder(8)
    fs.panel_label(ax, 'c', title='Abrupt drop', x_in=XC - 0.47, y_in=YL)
    os.makedirs(os.path.join(HERE, '..', 'figures'), exist_ok=True)
    fs.save(fig, os.path.join(HERE, '..', 'figures'), 'fig3')
    plt.close(fig)

if __name__ == '__main__':
    draw()
