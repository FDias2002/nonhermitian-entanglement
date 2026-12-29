"""Figure 2: lossy sawtooth chain, Bloch spectrum and decay rates at annihilation.

Data are read from data/fig2/. Parameters: J = Omega = 1, eta = 1/2, theta = pi/2,
kappa = sqrt(5)/2 (r0 = 1/2); (b) Delta = -2J cos 1; (c) k_* = 0.4 (grey),
k_* = 0 (colour), Delta = -2J cosh 0.6 (dashed).
"""
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
sys.path.insert(0, HERE)
import figstyle as fs  # noqa: E402
import model as s2    # noqa: E402

NAME = 'fig2_model'
DATA = os.path.join(HERE, '..', 'data', 'fig2')
KS_C, K_C = 0.4, 0.8


def draw():
    import matplotlib.pyplot as plt
    H = 1.95
    fig = fs.figure(fs.W2, H)
    Y1 = H - 0.17
    # (a) chain
    wa, ha = 2.72, 1.42
    axa = fs.add_axes_in(fig, 0.04, 0.22, wa, ha)
    xlo, xhi, ylo = -0.62, 4.62, -0.66
    s2.draw_schematic(axa, (xlo, xhi), (ylo, ylo + ha / wa * (xhi - xlo)))
    fs.panel_label(axa, 'a', title='Lossy sawtooth chain', x_in=0.04, y_in=Y1)
    # (b) spectrum with two IDPs
    x0, w, hb, gap, y0 = 3.36, 1.78, 0.555, 0.06, 0.40
    axG = fs.add_axes_in(fig, x0, y0, w, hb)
    axE = fs.add_axes_in(fig, x0, y0 + hb + gap, w, hb)
    s2.draw_b(axE, axG)
    for t in list(axG.texts):
        if t.get_text().startswith('$r_'):
            t.remove()
    fs.panel_label(axE, 'b', title='Imaginary Dirac points', x_in=x0 - 0.50, y_in=Y1)
    # (c) annihilation
    xc, wc, hc = 5.62, 1.26, 2 * hb + gap
    ax = fs.add_axes_in(fig, xc, y0, wc, hc)
    d = fs.read_csv(os.path.join(DATA, 'panel_e_A.csv'))
    g = fs.read_csv(os.path.join(DATA, 'panel_a_gapped.csv'))
    col = fs.outcome_color('annihilation')
    k = d['k']
    ax.plot(k, d['Gamma_plus_apart'], color=fs.GUIDE, lw=fs.LW_THIN, zorder=2)
    ax.plot(k, d['Gamma_minus_apart'], color=fs.GUIDE, lw=fs.LW_THIN, zorder=2)
    ax.plot(g['k'], g['Gamma_plus_gapped'], color=col, lw=fs.LW_THIN, ls=(0, (3.2, 1.8)), zorder=3)
    ax.plot(g['k'], g['Gamma_minus_gapped'], color=col, lw=fs.LW_THIN, ls=(0, (3.2, 1.8)), zorder=3)
    ax.plot(k, d['Gamma_minus_merged'], color=col, lw=fs.LW_THIN, zorder=4)
    ax.plot(k, d['Gamma_plus_merged'], color=col, lw=1.7, zorder=5)
    ax.plot([-KS_C, KS_C], [0.5, 0.5], ls='none', marker='o', ms=3.6, mfc=fs.INK, mec=fs.WHITE, mew=0.6, zorder=7)
    ax.set_xlim(-K_C, K_C)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks([-0.8, -0.4, 0, 0.4, 0.8])
    ax.set_yticks([0, 0.5, 1])
    fs.clean_ticks(ax)
    ax.set_xlabel(r'momentum, $k$')
    ax.set_ylabel(r'$\Gamma_\pm/\kappa$')
    fs.direct_label(ax, 0.0, 0.80, 'imaginary gap', color=col, dx=0, dy=0, ha='center', va='bottom')
    fs.panel_label(ax, 'c', title='Annihilation', x_in=xc - 0.46, y_in=Y1)
    os.makedirs(os.path.join(HERE, '..', 'figures'), exist_ok=True)
    fs.save(fig, os.path.join(HERE, '..', 'figures'), 'fig2')
    plt.close(fig)

if __name__ == '__main__':
    draw()
