"""Render Fig. S2 from the saved CSV data."""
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
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea

import figstyle as fs

OUT.mkdir(exist_ok=True)

def draw():
    DATA = DATA_ROOT / "figS2"
    SPECTRA = DATA / "spectra"
    PATHS = ("annihilation", "sqrt_ep", "linear_ep")
    CSV_OF = {"annihilation": "A", "sqrt_ep": "B", "linear_ep": "C"}
    KS_ABC, K_ABC = 0.4, 0.8
    KS_MIN, KS_MAX = 1e-3, 0.4
    H_FIG = 1.85
    Y0, H_FR = 0.40, 1.13
    W_ABC, G_ABC, XA = 1.23, 0.28, 0.46
    XD, WD = 5.46, 1.46
    Y_LET = Y0 + H_FR + 0.09
    GREY = fs.GUIDE
    LW_OCC = 1.7
    dash = (0, (3.2, 1.8))

    def title_label(ax, letter, title, colour, x_in, y_in):
        parts = [
            TextArea("(%s)" % letter, textprops=dict(size=fs.FS_PANEL, weight=fs.PANEL_WEIGHT, color=fs.INK)),
            TextArea(title, textprops=dict(size=fs.FS_TITLE, weight="normal", color=fs.ink_of(colour))),
        ]
        box = HPacker(children=parts, align="baseline", pad=0, sep=4.0)
        ab = AnnotationBbox(box, (x_in, y_in), xycoords=ax.figure.dpi_scale_trans, xybox=(0.0, 0.0),
                            boxcoords="offset points", box_alignment=(0.0, 0.0), frameon=False, pad=0.0,
                            annotation_clip=False, zorder=20)
        ax.add_artist(ab)

    fig = fs.figure(fs.W2, H_FIG)
    gap = fs.read_csv(str(DATA / "panel_a_gapped.csv"))
    titles = {"annihilation": "Annihilation", "sqrt_ep": "Square-root EP", "linear_ep": "Linear EP"}
    axes = []
    for j, path in enumerate(PATHS):
        d = fs.read_csv(str(SPECTRA / ("panel_e_%s.csv" % CSV_OF[path])))
        col = fs.outcome_color(path)
        x0 = XA + j * (W_ABC + G_ABC)
        ax = fs.add_axes_in(fig, x0, Y0, W_ABC, H_FR)
        axes.append(ax)
        k = d["k"]
        ax.plot(k, d["Gamma_plus_apart"], color=GREY, lw=fs.LW_THIN, zorder=2)
        ax.plot(k, d["Gamma_minus_apart"], color=GREY, lw=fs.LW_THIN, zorder=2)
        if path == "annihilation":
            ax.plot(gap["k"], gap["Gamma_plus_gapped"], color=col, lw=fs.LW_THIN, ls=dash, zorder=3)
            ax.plot(gap["k"], gap["Gamma_minus_gapped"], color=col, lw=fs.LW_THIN, ls=dash, zorder=3)
        ax.plot(k, d["Gamma_minus_merged"], color=col, lw=fs.LW_THIN, zorder=4)
        ax.plot(k, d["Gamma_plus_merged"], color=col, lw=LW_OCC, zorder=5)
        ax.plot([-KS_ABC, KS_ABC], [0.5, 0.5], ls="none", marker="o", ms=3.6, mfc=fs.INK, mec=fs.WHITE,
                mew=0.6, zorder=7)
        ax.set_xlim(-K_ABC, K_ABC)
        ax.set_ylim(0.0, 1.0)
        ax.set_xticks([-0.8, -0.4, 0, 0.4, 0.8])
        ax.set_yticks([0, 0.5, 1])
        fs.clean_ticks(ax)
        if j > 0:
            ax.set_yticklabels([])
        ax.set_xlabel(r"momentum, $k$")
        title_label(ax, "abc"[j], titles[path], col, x_in=(0.05 if j == 0 else x0 - 0.02), y_in=Y_LET)
    axes[0].set_ylabel(r"decay rates, $\Gamma_\pm/\kappa$")
    fs.direct_label(axes[0], 0.30, 0.705, "imaginary gap", color=fs.outcome_color("annihilation"),
                    dx=0, dy=0, ha="center", va="bottom")
    fs.direct_label(axes[2], 0.0, 0.585, r"$k_*=0.4$", color=GREY, dx=0, dy=0, ha="center", va="bottom")
    fs.direct_label(axes[2], 0.50, 0.30, r"$k_*=0$", color=fs.outcome_color("linear_ep"), dx=0, dy=-3,
                    ha="center", va="top")

    # (d) Jump size T_pm^{1/2}: solid = +k_*, dashed = -k_*
    p = fs.read_csv(str(DATA / "panel_d.csv"))
    ax = fs.add_axes_in(fig, XD, Y0, WD, H_FR)
    fs.log_axis(ax, "x")
    fs.log_axis(ax, "y")
    ax.set_xlim(KS_MIN, KS_MAX)
    ax.set_ylim(0.009, 1.3)
    ks = p["kstar"]
    kg = np.geomspace(0.03, 0.36, 40)
    ax.plot(kg, 0.3 * kg**0.5, color=fs.GUIDE, lw=fs.LW_GUIDE, ls=(0, (1.2, 1.6)), zorder=1)
    fs.direct_label(ax, 0.11, 0.3 * 0.11**0.5, r"$k_*^{1/2}$", color=fs.MUTED, dx=0, dy=-4, ha="center", va="top")

    for path in PATHS:
        col = fs.outcome_color(path)
        if path == "linear_ep":
            # T_+ == T_- on the linear-EP path
            ax.plot(ks, p["sqrtT_plus_linear_ep"], color=col, lw=fs.LW + 0.35, ls="-", zorder=2.5)
        else:
            ax.plot(ks, p["sqrtT_plus_" + path], color=col, lw=fs.LW, ls="-", zorder=3.5)
            ax.plot(ks, p["sqrtT_minus_" + path], color=col, lw=fs.LW, ls=(0, (3.6, 2.2)), zorder=4.0)

    # Line-style key: solid (+k_*), dashed (-k_*)
    hk = [
        Line2D([], [], color=fs.MUTED, lw=fs.LW, ls="-"),
        Line2D([], [], color=fs.MUTED, lw=fs.LW, ls=(0, (3.6, 2.2))),
    ]
    ax.legend(hk, [r"$+k_*$", r"$-k_*$"], loc="lower left", bbox_to_anchor=(0.01, 0.01),
              frameon=False, ncol=2, handlelength=1.4, handletextpad=0.35, columnspacing=0.8,
              fontsize=fs.FS_NOTE - 0.3)

    ax.set_xlabel(r"half-separation, $k_*$")
    ax.set_ylabel(r"jump size, $T_\pm^{1/2}$")
    fs.direct_label(ax, 1.25e-3, 0.866, "annihilation", color=fs.outcome_color("annihilation"),
                    dx=0, dy=-4, ha="left", va="top")
    fs.label_line(ax, ks, p["sqrtT_plus_sqrt_ep"], 0.006, "square-root EP", color=fs.outcome_color("sqrt_ep"),
                  offset=3.0, side="above")
    fs.label_line(ax, ks, p["sqrtT_plus_linear_ep"], 0.006, "linear EP", color=fs.outcome_color("linear_ep"),
                  offset=3.5, side="below")
    title_label(ax, "d", "Jump size at the IDPs", fs.INK, x_in=XD - 0.47, y_in=Y_LET)

    fs.save(fig, str(OUT), "figS2")
    plt.close(fig)

if __name__ == '__main__':
    draw()
