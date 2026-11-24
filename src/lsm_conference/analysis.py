"""B11 analysis: paired arm differences on the official test, hierarchical bootstrap, Holm correction.

correct arrays are (S seeds, R recordings) booleans, recordings in one fixed order; subjects (R,) labels them.
Primary estimate: L - T in accuracy points, recording-level accuracy averaged over seeds.
Bootstrap (PLAN B11): resample subjects with replacement, then seeds with replacement; percentile 95 % interval.
"""
import numpy as np


def paired_difference(a, b):
    return float(100 * (np.mean(a) - np.mean(b)))


def hierarchical_bootstrap(a, b, subjects, n=10000, seed=20261124):
    a, b = np.asarray(a, float), np.asarray(b, float); rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(subjects == s) for s in np.unique(subjects)]
    diff = a - b; s = len(diff); stats = np.empty(n)
    for i in range(n):
        rows = np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))])
        seeds = rng.integers(s, size=s)
        stats[i] = 100 * diff[np.ix_(seeds, rows)].mean()
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return {'estimate': paired_difference(a, b), 'lo': float(lo), 'hi': float(hi),
            'p_one_sided': float((np.sum(stats <= 0) + 1) / (n + 1))}


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); m = len(p); out = np.empty(m); running = 0.
    for k, i in enumerate(order):
        running = max(running, min(1., (m - k) * p[i])); out[i] = running
    return out


def verdict(estimate, lower):
    """PLAN Phase B verdict: success needs >= +3 points and lower 95 % bound > 0."""
    if estimate < 3:
        return 'negative'
    return 'success' if lower > 0 else 'inconclusive'
