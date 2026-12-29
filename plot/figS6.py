#!/usr/bin/env python3
"""Render Fig. S6: correlations and block-entropy relaxation.

(a) norm of the 2x2 correlation block between two cells at distance n;
(b) relaxation of the entropy of a block of 32 cells.

Data: data/figS6/results.npz and data/figS6/sweep.npz.
"""
from pathlib import Path

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import argrelmax

import sys

sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent
ROOT = H.parent
STY = ROOT / "src"
sys.path.insert(0, str(STY))

import figstyle as fs

(ROOT / "figures").mkdir(exist_ok=True)
R = np.load(ROOT / "data/figS6/results.npz")
W = np.load(ROOT / "data/figS6/sweep.npz")
D = float(W["D"])
cK = lambda k: mpl.colormaps["viridis"](0.12 + 0.42 * k / 0.2)
cQ = lambda q: mpl.colormaps["plasma"](0.25 + 0.45 * q / 0.4)
F = fs.FS_NOTE
fig = fs.figure(fs.W2, 2.45)
a = fs.add_axes_in(fig, 0.55, 0.42, 2.72, 1.72)
b = fs.add_axes_in(fig, 4.05, 0.42, 2.45, 1.72)

n = R["c1_ns"]
for k, m in ((0.05, "o"), (0.2, "s")):
    y = R[f"c1_norms_kstar_{k:.2f}"]
    i = argrelmax(y)[0]
    a.plot(n, y, color=cK(k), lw=0.5, alpha=0.5)
    a.plot(n[i], y[i], m, ms=2.3, mew=0, color=cK(k))
n2 = R["c2_ns"]
a.plot(n2, R["c2_norms_q_0.00"], color="k", lw=1.5)
a.plot(n2, R["c2_norms_q_0.40"], color=cQ(0.4), lw=1.2, ls="--")
g = np.array([25, 400])
a.plot(g, 1.0 / g, color="0.4", lw=0.8, ls=":")
a.set(xscale="log", yscale="log", xlim=(1, 420), ylim=(1e-8, 1),
      xlabel="distance between cells, $n$", ylabel="correlation norm")
a.text(75, 0.03, "$1/n$", color="0.3", fontsize=F)
a.text(1.25, 2.2e-5, "two IDPs", fontsize=F)
for k, m, y in ((0.05, "o", 3.5e-6), (0.2, "s", 5.5e-7)):
    a.plot([1.38], [y * 1.5], m, ms=2.8, mew=0, color=cK(k))
    a.text(1.6, y, f"$k_* = {k}$", color=cK(k), fontsize=F)
a.text(26, 2e-6, "merging point", fontsize=F)
a.text(17.5, 3e-8, "$q = 0.4$", color=cQ(0.4), fontsize=F, ha="right")

t = W["Dt"] / D
for k in (0.2, 0.1, 0.05):
    y = np.abs(W[f"kstar_{k:.2f}"])
    b.plot(t, y, color=cK(k), lw=1.1)
b.plot(t, np.abs(W["merge_0.00"]), color="k", lw=1.5)
for q in (0.05, 0.1, 0.2, 0.4):
    b.plot(t, np.abs(W[f"q_{q:.2f}"]), color=cQ(q), lw=1.1, ls="--")
b.set(xscale="log", yscale="log", xlim=(10, t[-1]), ylim=(1e-6, 5),
      xlabel="time, $Jt$", ylabel="distance from final entropy")
for v, y, c, s in ((0.05, 3.4e-4, cK(0.05), "$k_* = 0.05$"), (0.1, 1.35e-4, cK(0.1), "$0.1$"),
                   (0.2, 5.5e-5, cK(0.2), "$0.2$")):
    b.text(1.015, (np.log10(y) + 6) / (np.log10(5) + 6), s, transform=b.transAxes,
           color=c, fontsize=F, va="center")
b.text(6e3, 0.9, "merging point", fontsize=F)
for q, x in ((0.4, 72), (0.2, 270), (0.1, 1050), (0.05, 4100)):
    b.text(x, 1.7e-6, f"$q = {q}$" if q == 0.4 else f"${q}$", color=cQ(q), fontsize=F, ha="right")
fs.panel_label(a, "a", title="Correlations")
fs.panel_label(b, "b", title="Relaxation of a block")
fs.save(fig, str(ROOT / "figures"), "figS6")
plt.close(fig)
