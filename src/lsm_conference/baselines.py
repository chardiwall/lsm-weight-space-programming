"""Baselines (B5): O original reservoir, T tuned global gains, input-only readouts.

T: w_in x a, w_rec x b over GRID x GRID (UNVERIFIED); pick the best CV accuracy, ties to the point nearest
(1, 1) in log2 distance, then to the earlier evaluation. g_in calibration: geometric bisection until the median
E rate on the calibration recordings lies in [lo_hz, hi_hz] (B1 rule, UNVERIFIED target).
Input-only: per-view clip counts in W equal windows (same crops as the reservoir), count or log1p.
"""
import math

import numpy as np

from .records import Graph

GRID = (0.5, 0.75, 1, 1.5, 2)


def t_grid():
    return [(a, b) for a in GRID for b in GRID]


def scaled(graph, a, b):
    return Graph(graph.w_in * a, graph.w_rec * b, graph.excitatory)


def pick_t(results):
    """results [((a, b), cv_accuracy)] in evaluation order -> chosen (a, b)."""
    best = max(acc for _, acc in results)
    tied = [p for p, acc in results if acc == best]
    return min(tied, key=lambda p: math.hypot(math.log2(p[0]), math.log2(p[1])))  # min keeps the first of ties


def calibrate_g_in(make, measure, lo_hz, hi_hz, g=1.0, max_iter=40):
    """make(g) -> graph, measure(graph) -> median E rate (Hz). Returns (g, [(g, rate)])."""
    hist, low, high = [], None, None
    for _ in range(max_iter):
        r = measure(make(g)); hist.append((g, r))
        if lo_hz <= r <= hi_hz:
            return g, hist
        if r < lo_hz:
            low = g
        else:
            high = g
        g = math.sqrt(low * high) if low and high else (g * 4 if high is None else g / 4)
    raise RuntimeError(f'g_in calibration did not reach [{lo_hz}, {hi_hz}] Hz: {hist}')


def input_features(clips, views, windows, transform):
    """clips R*V csr (T, J) -> (R, V, windows*J) counts per window (window-major), optionally log1p."""
    out = []
    for c in clips:
        t = c.shape[0]; edges = np.linspace(0, t, windows + 1).astype(int)
        out.append(np.concatenate([np.asarray(c[a:b].sum(0)).ravel() for a, b in zip(edges[:-1], edges[1:])]))
    x = np.asarray(out, np.float64).reshape(len(clips) // views, views, -1)
    return np.log1p(x) if transform == 'log1p' else x
