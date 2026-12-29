#!/usr/bin/env python3
"""Render Fig. S4: momentum-space eigenstate infidelity across the three merging paths.

Output: figures/figS4.{pdf,png}
"""
import os
import sys
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
OUT = ROOT / "figures"
sys.path.insert(0, str(SRC))

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

import figstyle as fs


def sawtooth_u(k, Delta, kappa, J=1.0, Om=1.0, eta=0.5, theta=np.pi / 2):
    """Normalized occupied right eigenvector u_k^(+) with Im(lambda_k) >= 0."""
    k = np.atleast_1d(np.asarray(k, dtype=float))
    w = -2.0 * J * np.cos(k)
    t = Om * (1.0 + eta * np.exp(1j * (theta - k)))
    d = 0.5 * (w - Delta + 1j * kappa)
    lam = np.sqrt(d * d + np.abs(t) ** 2 + 0j)
    flip = (lam.imag < 0.0) | ((lam.imag == 0.0) & (lam.real < 0.0))
    lam = np.where(flip, -lam, lam)
    v1 = t
    v2 = lam - d
    nrm = np.sqrt(np.abs(v1) ** 2 + np.abs(v2) ** 2)
    return np.stack([v1 / nrm, v2 / nrm], axis=-1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    kstars = [0.4, 0.2, 0.1, 0.02]
    segs = [
        np.linspace(-2.5, -1.0 - 1e-5, 450),
        np.linspace(-1.0 + 1e-5, 1.0 - 1e-5, 700),
        np.linspace(1.0 + 1e-5, 2.5, 450),
    ]

    fig = fs.figure(fs.W2, 2.34)
    w_ax = 1.84
    h_ax = 1.60
    y0 = 0.42
    xs = [0.56, 2.75, 4.94]
    axes = [fs.add_axes_in(fig, x, y0, w_ax, h_ax) for x in xs]

    specs = [
        (
            "a",
            "Annihilation",
            fs.outcome_color("annihilation"),
            [0.64, 0.42, 0.20, 0.0],
            lambda ks: (np.pi / 2, np.sqrt(5.0) * 0.5),
            (np.pi / 2, np.sqrt(5.0) * 0.5),
        ),
        (
            "b",
            "Square-root EP",
            fs.outcome_color("sqrt_ep"),
            [0.64, 0.42, 0.20, 0.0],
            lambda ks: (np.pi / 2, 2.0 * np.sqrt(1.25 - 2.0 * np.sin(ks))),
            (np.pi / 2, np.sqrt(5.0)),
        ),
        (
            "c",
            "Linear EP",
            fs.ink_of(fs.outcome_color("linear_ep")),
            [0.45, 0.28, 0.12, 0.0],
            lambda ks: (0.0, 2.0 * np.sqrt(1.25 + np.cos(ks) - 2.0 * np.sin(ks))),
            (0.0, 3.0),
        ),
    ]
    lss = [":", "-.", "--", "-"]
    lws = [1.20, 1.20, 1.30, 1.45]

    for idx, (ax, (ltr, title, base_col, tints, path_fn, merged_fn)) in enumerate(zip(axes, specs)):
        fs.style_axes(ax)
        th_m, ka_m = merged_fn
        if idx == 0:
            ax.fill_between([-1, 1], [0, 0], [0.75, 0.75], color=fs.FILL, zorder=0)
            ax.plot([-1, -1, 1, 1], [0, 0.75, 0.75, 0], ls="--", color=fs.GUIDE, lw=0.8, zorder=1)
            ax.text(
                0.0,
                0.34,
                "piecewise-\nconstant\n$T_0 = 0.75$",
                ha="center",
                va="center",
                fontsize=fs.FS_NOTE - 0.3,
                color=fs.MUTED,
            )
        else:
            ax.axvline(-1.0, ls=":", color=fs.RULE, lw=0.7, zorder=0)
            ax.axvline(1.0, ls=":", color=fs.RULE, lw=0.7, zorder=0)
            ax.axhline(0.0, ls="-", color=fs.RULE, lw=0.5, zorder=0)

        for ks, w_t, ls, lw in zip(kstars, tints, lss, lws):
            col = fs.tint(base_col, w_t) if w_t > 0 else base_col
            th, ka = path_fn(ks)
            for ug in segs:
                kv = ug * ks
                u_ks = sawtooth_u(kv, -2.0 * np.cos(ks), ka, theta=th)
                u_m = sawtooth_u(kv, -2.0, ka_m, theta=th_m)
                inf = 1.0 - np.abs(np.sum(u_ks.conj() * u_m, axis=-1)) ** 2
                ax.plot(ug, inf, color=col, ls=ls, lw=lw, zorder=2 + (1 - w_t))

        ax.set_xlim(-2.5, 2.5)
        ax.set_ylim(-0.05, 1.04)
        ax.set_xticks([-2, -1, 0, 1, 2])
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"] if idx == 0 else [])
        ax.set_xlabel("momentum, $k/k_*$")
        if idx == 0:
            ax.set_ylabel(r"infidelity, $1 - |u_k(k_*)^\dagger u_k(0)|^2$")
        elif idx == 1:
            ax.text(
                0.0,
                0.80,
                "asymmetric,\none-sided " + r"$\sqrt{k}$ cusp ($k>0$)",
                ha="center",
                va="center",
                fontsize=fs.FS_NOTE - 0.3,
                color=fs.ink_of(base_col),
            )
        elif idx == 2:
            ax.text(
                -0.2,
                0.42,
                "symmetric,\n" + r"$|k|$ kink at $k = 0$",
                ha="center",
                va="center",
                fontsize=fs.FS_NOTE - 0.2,
                color=base_col,
            )
            legend_tints = [0.55, 0.35, 0.15, 0.0]
            handles = [
                mpl.lines.Line2D(
                    [],
                    [],
                    color=fs.tint(fs.INK, w_t) if w_t > 0 else fs.INK,
                    ls=ls,
                    lw=lw,
                    label=rf"$k_* = {ks:g}$",
                )
                for ks, w_t, ls, lw in zip(kstars, legend_tints, lss, lws)
            ]
            ax.legend(
                handles=handles,
                loc="upper right",
                frameon=False,
                fontsize=fs.FS_NOTE - 0.2,
                handlelength=1.6,
                handletextpad=0.35,
                labelspacing=0.25,
            )

        fs.panel_label(ax, ltr, title=title)

    fs.save(fig, str(OUT), "figS4")
    plt.close(fig)


if __name__ == "__main__":
    main()
