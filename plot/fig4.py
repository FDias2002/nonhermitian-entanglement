"""Render Fig. 4 from the saved CSV data."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data"
STY = ROOT / "src"
OUT = ROOT / "figures"
sys.path.insert(0, str(STY))

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import figstyle as fs

OUT.mkdir(exist_ok=True)

def tag(v):
    return ("%g" % v).replace(".", "p")


def draw():
    DATA = DATA_ROOT / "fig4"
    A = fs.read_csv(str(DATA / "panel_a_infidelity.csv"))
    B = fs.read_csv(str(DATA / "panel_b_sine_eigs.csv"))
    C = fs.read_csv(str(DATA / "panel_c_entropy.csv"))

    NAVY = fs.outcome_color("annihilation")
    KSTARS = (0.4, 0.2, 0.1)
    XS = (5.0, 20.0, 80.0)
    RS = (0.0, 0.5, 0.9)
    QMAX = 3.0
    GMIN = 1e-3
    R0 = 0.5

    # Sequential navy lightness and line style
    STYLE_A = {
        0.4: (fs.tint(NAVY, 0.56), ":",  1.15),
        0.2: (fs.tint(NAVY, 0.28), "--", 1.15),
        0.1: (NAVY,                "-",  1.30),
    }
    STYLE_B = {5.0: ("#9A9A9A", "o"), 20.0: (fs.MUTED, "D"), 80.0: (fs.INK, "s")}

    H_FIG = 2.0
    YB, FH = 0.40, 1.33
    YL = YB + FH + 0.10
    XA, WA = 0.50, 1.92
    XB, WB = 3.13, 1.72
    XC, WC = 5.60, 1.30

    fig = fs.figure(fs.W2, H_FIG)

    # (a) Infidelity, with breaks at q = -1 and +1
    ax = fs.add_axes_in(fig, XA, YB, WA, FH)
    ax.set_xlim(-QMAX, QMAX)
    ax.set_ylim(-0.04, 1.0)
    T0 = 1.0 - R0**2
    ax.add_patch(mpl.patches.Rectangle((-1, 0), 2, T0, fc=fs.tint(fs.GUIDE, 0.88), ec="none", zorder=0.5))
    ax.plot([-QMAX, -1, -1, 1, 1, QMAX], [0, 0, T0, T0, 0, 0], color=fs.GUIDE, lw=fs.LW_GUIDE + 0.2,
            ls=(0, (3.0, 2.0)), zorder=1)
    handles = []
    for n, ks in enumerate(KSTARS):
        col, ls, lw = STYLE_A[ks]
        y = A["I_ks" + tag(ks)]
        for s in (-1, 0, 1):
            msk = A["segment"] == s
            ax.plot(A["q"][msk], y[msk], color=col, ls=ls, lw=lw, zorder=3 + 0.1 * n, solid_capstyle="butt")
        handles.append(Line2D([], [], color=col, ls=ls, lw=lw, label=r"$k_*=%g$" % ks))
    leg = ax.legend(handles=handles, loc="center right", bbox_to_anchor=(1.0, 0.47), handlelength=1.45,
                    handletextpad=0.4, labelspacing=0.25, borderaxespad=0.2)
    for t, h in zip(leg.get_texts(), handles):
        t.set_color(fs.ink_of(h.get_color()))
    ax.text(0.0, 0.335, "piecewise-\nconstant\n" + r"$1-\mathrm{Tr}\;PQ$", ha="center", va="center",
            size=fs.FS_NOTE, color=fs.MUTED, linespacing=1.15, zorder=2)
    ax.text(-1.12, T0, r"$T_0$", ha="right", va="center", size=fs.FS_NOTE, color=fs.MUTED, zorder=2)
    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    fs.clean_ticks(ax)
    ax.set_xlabel(r"momentum, $k/k_*$")
    ax.set_ylabel(r"infidelity, $1-|u_k(k_*)^\dagger u_k(0)|^2$", labelpad=3.0)
    fs.panel_label(ax, "a", title="Piecewise-constant approximation", x_in=0.04, y_in=YL)

    # (b) Sine-kernel spectrum
    ax = fs.add_axes_in(fig, XB, YB, WB, FH)
    ax.set_xlim(0, 32)
    ax.set_ylim(-0.05, 1.05)
    curves = {}
    for n, x in enumerate(XS):
        col, mk = STYLE_B[x]
        g = B["gamma_x%d" % x]
        m = B["m"]
        last = int(np.argmax(g < GMIN))
        m, g = m[: last + 1], g[: last + 1]
        curves[x] = (m, g)
        z = 2 + (n if x != 20.0 else 3)
        ax.plot(m, g, color=col, lw=fs.LW_THIN, zorder=z)
        ax.plot(m, g, ls="none", marker=mk, ms=3.3, mfc=fs.WHITE, mec=col, mew=0.8, zorder=z + 0.5)

    def m_at(x, level):
        m, g = curves[x]
        i = int(np.argmax(g < level))
        return m[i - 1] + (g[i - 1] - level) / (g[i - 1] - g[i])

    lab = dict(size=fs.FS_NOTE, va="center", zorder=8)
    ax.text(m_at(80.0, 0.5) - 1.3, 0.5, r"$x=80$", ha="right", color=fs.ink_of(STYLE_B[80.0][0]), **lab)
    ax.text(m_at(20.0, 0.5) + 1.1, 0.5, r"$x=20$", ha="left", color=fs.ink_of(STYLE_B[20.0][0]), **lab)
    ax.text(m_at(5.0, 0.24), 0.24, r"$x=5$", ha="center", color=fs.ink_of(STYLE_B[5.0][0]),
            bbox=dict(boxstyle="square,pad=0.08", fc=fs.WHITE, ec="none"), **lab)
    ax.set_xticks([0, 10, 20, 30])
    ax.set_yticks([0, 0.5, 1])
    fs.clean_ticks(ax)
    ax.set_xlabel(r"index, $m$")
    ax.set_ylabel(r"eigenvalue, $\gamma_m(x)$", labelpad=3.0)
    fs.panel_label(ax, "b", title="Sine-kernel spectrum", x_in=XB - 0.47, y_in=YL)

    # (c) Entropy of one eigenmode
    ax = fs.add_axes_in(fig, XC, YB, WC, FH)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.82)
    for n, r in enumerate(RS):
        col = fs.colour_r(r)
        y = C["h_r" + tag(r)]
        ax.plot(C["gamma"], y, color=col, lw=fs.LW, zorder=3 + 0.1 * n)
        ypk = float(np.interp(0.5, C["gamma"], y))
        below = (r == 0.5)
        ax.text(0.5, ypk + (-0.035 if below else 0.03), fs.label_r(r), ha="center",
                va="top" if below else "bottom", size=fs.FS_NOTE, color=fs.ink_of(col), zorder=6)
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    fs.clean_ticks(ax)
    ax.set_xlabel(r"eigenvalue, $\gamma$")
    ax.set_ylabel(r"entropy, $h(\nu(\gamma;r))$", labelpad=3.0)
    fs.panel_label(ax, "c", title="Entropy and overlap", x_in=XC - 0.47, y_in=YL)

    fs.save(fig, str(OUT), "fig4")
    plt.close(fig)

if __name__ == '__main__':
    draw()
