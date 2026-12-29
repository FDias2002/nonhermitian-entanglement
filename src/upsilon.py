"""Crossover function G_r(x) with an adjustable number of Nystrom nodes."""
import math

import numpy as np

import idplib as L


def gammas(x, n):
    t, wt = L.gl(n)
    u = 0.5 * x * (t + 1)
    w = 0.5 * x * wt
    d = u[:, None] - u[None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        K = np.where(d == 0, 1 / math.pi, np.sin(d) / (math.pi * d))
    sw = np.sqrt(w)
    return np.clip(np.linalg.eigvalsh(sw[:, None] * K * sw[None, :]), 0, 1)


def num(gg, r):
    q = 4 * gg * (1 - gg) * (1 - r * r)
    return 0.5 * q / (1 + np.sqrt(np.maximum(0.0, 1 - q)))


def G(x, r, n=None):
    if x <= 0:
        return 0.0
    if n is None:
        n = int(1.5 * x) + 60
    return float(2 * np.sum(L.hbin(num(gammas(x, n), r))))
