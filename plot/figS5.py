"""Render Fig. S5 from the saved CSV data."""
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

def draw():
    DATA = DATA_ROOT / "figS5"
    F = fs.read_csv(str(DATA / "finite_size.csv"))
    Lm = fs.read_csv(str(DATA / "limit.csv"))
    E = fs.read_csv(str(DATA / "ep_law.csv"))
    meta = fs.read_json(str(DATA / "meta.json"))

    KEYS = ("annihilation", "sqrt_ep", "linear_ep")
    PATH_CODE = {"annihilation": 0, "sqrt_ep": 1, "linear_ep": 2}
    TAG = {"annihilation": "ann", "sqrt_ep": "sqrt", "linear_ep": "lin"}
    ELL_SMALL, ELL_LARGE = 64, 2048
    Q_MAX, K_MAX, K_EDGE, K_LEAD_MAX = 0.2, 0.4, 0.43, 0.1
    FIG_W, FIG_H = fs.W2, 2.15
    BOT, HGT = 0.41, 1.45
    XA, WA = 0.50, 3.44
    XB1, WB, GB = 4.70, 1.07, 0.08
    Y_LETTER = BOT + HGT + 0.12
    LW_LIM = 3.2
    TINT_LIM = {"annihilation": 0.62, "sqrt_ep": 0.58, "linear_ep": 0.45}
    MS_OPEN, MS_FILL = 5.0, 2.5
    LS_TWO, LS_LEAD = (0, (3.6, 1.9)), (0, (1.0, 1.5))
    LABEL_AT = {"annihilation": (0.25, 5.0, "above"), "sqrt_ep": (0.25, 5.0, "above"),
                "linear_ep": (0.175, 6.5, "below")}

    col = {k: fs.outcome_color(k) for k in KEYS}
    mk = {k: fs.outcome_marker(k) for k in KEYS}
    lim_col = {k: fs.tint(col[k], TINT_LIM[k]) for k in KEYS}

    fig = fs.figure(FIG_W, FIG_H)
    axa = fs.add_axes_in(fig, XA, BOT, WA, HGT)
    xb2 = XB1 + WB + GB
    axb1 = fs.add_axes_in(fig, XB1, BOT, WB, HGT)
    axb2 = fs.add_axes_in(fig, xb2, BOT, WB, HGT)
    y_xlab = BOT - 0.215

    # (a) Coefficient across the merging point
    ax = axa
    XL = (-Q_MAX - 0.022, K_EDGE)
    YL = (-0.035, 0.665)
    ax.set_xlim(*XL)
    ax.set_ylim(*YL)
    ax.axvline(0.0, color=fs.GUIDE, lw=fs.LW_GUIDE, ls=(0, (3.0, 2.0)), zorder=0)
    k = Lm["kstar"]
    for key in KEYS:
        z = Lm["zeta_sum_" + TAG[key]]
        kk = np.concatenate([[0.0], k])
        zz = np.concatenate([[z[0] if key == "annihilation" else 0.0], z])
        ax.plot(kk, zz, color=lim_col[key], lw=LW_LIM, solid_capstyle="butt", zorder=1)
    ax.plot([XL[0], 0.0], [0.0, 0.0], color=lim_col["annihilation"], lw=LW_LIM, solid_capstyle="butt", zorder=1)
    for key in KEYS:
        for l, ms, fill in ((ELL_SMALL, MS_OPEN, False), (ELL_LARGE, MS_FILL, True)):
            m = ((F["path"] == PATH_CODE[key]) & (F["ell"] == l) & (F["abscissa"] >= XL[0])
                 & (F["abscissa"] <= K_MAX + 1e-9))
            x, y = F["abscissa"][m], F["b_ell"][m]
            if fill:
                ax.plot(x, y, ls="none", marker=mk[key], ms=ms, mfc=col[key], mec=col[key], mew=0.0, zorder=6)
            else:
                ax.plot(x, y, ls="none", marker=mk[key], ms=ms, mfc=fs.WHITE, mec=col[key], mew=fs.MEW, zorder=5)
    xt = [-0.2, -0.1, 0, 0.1, 0.2, 0.3, 0.4]
    ax.set_xticks(xt)
    ax.set_xticklabels(["%g" % abs(v) for v in xt])
    ax.set_yticks([0, 0.2, 0.4, 0.6])
    fs.clean_ticks(ax, "y")
    ax.set_ylabel(r"coefficient of $\ln\ell$")
    tr = ax.get_xaxis_transform()
    lab_y = (y_xlab - BOT) / HGT
    ax.text(XL[1] / 2, lab_y, r"half-separation of the two IDPs, $k_*$", transform=tr, ha="center", va="top",
            size=fs.FS_LABEL)
    ax.text(XL[0] / 2, lab_y, r"beyond the merging point, $q$", transform=tr, ha="center", va="top",
            size=fs.FS_LABEL)
    ax.text(XL[0] / 2, 0.075, "imaginary gap,\nno IDPs", ha="center", va="bottom", size=fs.FS_NOTE,
            color=fs.MUTED, linespacing=1.15)
    ax.text(-0.011, 0.30, "merging point", rotation=90, ha="right", va="center", size=fs.FS_NOTE, color=fs.MUTED)
    ax.text(-0.011, meta["two_zeta_r0"], r"$2\zeta(r_0)$", ha="right", va="center", size=fs.FS_NOTE,
            color=fs.ink_of(col["annihilation"]))
    for key, (at, off, side) in LABEL_AT.items():
        fs.label_line(ax, k, Lm["zeta_sum_" + TAG[key]], at, fs.OUTCOME_NAME[key], color=col[key], offset=off, side=side)
    hk = [
        Line2D([], [], color=fs.tint(fs.INK, 0.6), lw=LW_LIM, solid_capstyle="butt"),
        Line2D([], [], ls="none", marker="o", ms=MS_OPEN, mfc=fs.WHITE, mec=fs.INK, mew=fs.MEW),
        Line2D([], [], ls="none", marker="o", ms=MS_FILL, mfc=fs.INK, mec=fs.INK, mew=0.0),
    ]
    lg = ax.legend(hk, [r"$\ell\to\infty$", r"$b_\ell$, $\ell=%d$" % ELL_SMALL, r"$b_\ell$, $\ell=%d$" % ELL_LARGE],
                   loc="lower right", bbox_to_anchor=(1.0, 0.03), handlelength=1.6, labelspacing=0.25)
    lg.set_zorder(8)
    fs.panel_label(ax, "a", title="Across the merging point", x_in=0.05, y_in=Y_LETTER)

    # (b) Near-EP coefficient with the same thick band as (a)
    for ax, key in ((axb1, "sqrt_ep"), (axb2, "linear_ep")):
        t, c = TAG[key], col[key]
        cl = fs.ink_of(c)
        fs.log_axis(ax, "x")
        fs.log_axis(ax, "y")
        ax.set_xlim(7e-4, 0.7)
        ax.set_ylim(1e-3, 1.0)
        # Exact ell -> infinity coefficient
        ax.plot(E["kstar"], E["exact_" + t], color=lim_col[key], lw=LW_LIM, solid_capstyle="butt", zorder=1)
        ml = E["kstar"] <= K_LEAD_MAX * (1 + 1e-9)
        ax.plot(E["kstar"][ml], E["leading_" + t][ml], color=cl, lw=fs.LW_THIN, ls=LS_LEAD, zorder=2)
        ax.plot(E["kstar"], E["two_term_" + t], color=cl, lw=fs.LW_THIN, ls=LS_TWO, zorder=3)
        ax.text(0.07, 0.94, fs.OUTCOME_NAME[key], transform=ax.transAxes, ha="left", va="top", size=fs.FS_NOTE,
                color=fs.ink_of(c))
    axb1.set_ylabel(r"coefficient, $\zeta(r_+)+\zeta(r_-)$")
    axb2.tick_params(labelleft=False)
    fig.text((XB1 + xb2 + WB) / 2 / FIG_W, y_xlab / FIG_H, r"half-separation, $k_*$", ha="center", va="top",
             size=fs.FS_LABEL)
    hl = [
        Line2D([], [], color=fs.tint(fs.INK, 0.6), lw=LW_LIM, solid_capstyle="butt"),
        Line2D([], [], color=fs.INK, lw=fs.LW_THIN, ls=LS_TWO),
        Line2D([], [], color=fs.INK, lw=fs.LW_THIN, ls=LS_LEAD),
    ]
    lg = axb1.legend(hl, [r"exact ($\ell\to\infty$)", "two-term law", "leading term"],
                     loc="lower right", bbox_to_anchor=(1.04, -0.01), handlelength=1.6, labelspacing=0.22,
                     fontsize=fs.FS_NOTE - 0.5)
    lg.set_zorder(8)
    fs.panel_label(axb1, "b", title="Near an exceptional point", x_in=XB1 - 0.50, y_in=Y_LETTER)

    fs.save(fig, str(OUT), "figS5")
    plt.close(fig)

if __name__ == '__main__':
    draw()
