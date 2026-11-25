"""Descriptive representation geometry; every function returns None for zero variance.
Citations below are from memory and UNVERIFIED until added to research_notes/.

Participation ratio PR = (sum_i l_i)^2 / sum_i l_i^2 over covariance eigenvalues l_i
(Gao et al. 2017, bioRxiv 214262 [preprint, not peer-reviewed]; also Recanatesi et al. 2022).
Effective rank = exp(H(p)), p_i = s_i / sum s over singular values s_i (Roy & Vetterli 2007, EUSIPCO).
Scatter ratio = tr(S_between) / tr(S_within) (Fisher-style class separation).
"""
import numpy as np


def _spectrum(x):
    """Eigenvalues of the centred second-moment matrix, via the smaller Gram side. x:(n,d)."""
    xc = np.asarray(x, np.float64) - np.mean(x, 0)
    gram = xc @ xc.T if xc.shape[0] < xc.shape[1] else xc.T @ xc
    values = np.clip(np.linalg.eigvalsh(gram), 0, None)
    return None if values.sum() <= 1e-12 * max(1., np.abs(xc).max() ** 2) else values


def participation_ratio(x):
    v = _spectrum(x)
    return None if v is None else float(v.sum() ** 2 / np.sum(v ** 2))


def effective_rank(x):
    v = _spectrum(x)
    if v is None:
        return None
    s = np.sqrt(v); p = s[s > 0] / s.sum()
    return float(np.exp(-np.sum(p * np.log(p))))


def scatter_ratio(x, y):
    x = np.asarray(x, np.float64); y = np.asarray(y); mu = x.mean(0)
    between = within = 0.
    for c in np.unique(y):
        xc = x[y == c]; mc = xc.mean(0)
        between += len(xc) * np.sum((mc - mu) ** 2); within += np.sum((xc - mc) ** 2)
    return None if within <= 0 or between + within <= 0 else float(between / within)


def class_distances(x, y):
    """Mean Euclidean distance across distinct recording pairs, grouped by label agreement."""
    x = np.asarray(x, np.float64)
    x = x - x.mean(0)
    y = np.asarray(y)
    gram = x @ x.T
    i, j = np.triu_indices(len(x), 1)
    squared = gram[i, i] + gram[j, j] - 2 * gram[i, j]
    distance = np.sqrt(np.maximum(squared, 0))
    within = y[i] == y[j]
    return {name: float(distance[mask].mean()) if mask.any() else None
            for name, mask in [('within_class', within), ('between_class', ~within)]}
