"""Readout probes for A2 (compression vs readout limit), all subject-grouped and leakage-free.

A fit-predict function has the signature fp(x_fit (n,d), y_fit (n,), g_fit (n,), x_held (h,d)) -> (h,) labels.
Scalers, PCA bases and hyperparameters are learned from the fitting rows only. Hyperparameters are chosen by
inner 4-fold subject-grouped CV on the fitting rows (ties to the smaller value). All work goes through
Gram matrices, so d = 160,000 columns costs one (n+h)x(n+h) product per call.
Ridge: normalised penalty n*lambda with an unpenalised intercept (as lsm_conference.ridge), here in kernel form.
"""
from types import SimpleNamespace

import numpy as np

from .folds import group_folds
from .ridge import fit_scaler

INNER_FOLDS, INNER_SEED = 4, 20261124


def subject_folds(y, groups, k, seed):
    samples = [SimpleNamespace(sample_id=str(i), group_id=str(g), label=int(c), split='train')
               for i, (g, c) in enumerate(zip(groups, y))]
    return group_folds(samples, k, seed)


def grouped_cv(fit_predict, x, y, groups, folds):
    """Out-of-fold accuracy, pooled over all held rows."""
    correct = sum(int(np.sum(fit_predict(x[tr], y[tr], groups[tr], x[va]) == y[va])) for tr, va in folds)
    return correct / sum(len(va) for _, va in folds)


def _standard_gram(xf, xh, weights=None):
    """Linear Gram of [fit; held] after a fit-only z-score, then optional column weights (d,) (e.g. block
    weights 1/sqrt(d_block), applied after scaling so the z-score cannot undo them). Returns (G, n)."""
    mu, sd = fit_scaler(np.asarray(xf, np.float64))
    z = (np.vstack([xf, xh]).astype(np.float64) - mu) / sd
    if weights is not None:
        z *= weights
    return z @ z.T, len(xf)


def _kernel_ridge(k_ff, t_f, k_hf, lambdas):
    """Dual ridge with feature-space centring (= unpenalised intercept). Returns [(h, K) scores] per lambda."""
    n = len(k_ff); col = k_ff.mean(0); tot = col.mean()
    kc = k_ff - col[None] - col[:, None] + tot
    kh = k_hf - col[None] - k_hf.mean(1, keepdims=True) + tot
    mean = t_f.mean(0); values, vectors = np.linalg.eigh(kc)
    values = np.clip(values, 0, None); proj = vectors.T @ (t_f - mean)
    return [kh @ (vectors @ (proj / (values[:, None] + n * lam))) + mean for lam in lambdas]


def _inner_pick(gram, y, g, scorer, grid):
    """Pick the grid entry with the best inner-CV accuracy on the fitting block of `gram`."""
    folds = subject_folds(y, g, INNER_FOLDS, INNER_SEED)
    score = np.zeros(len(grid))
    for tr, va in folds:
        score += [np.sum(p == y[va]) for p in scorer(gram, tr, va, y[tr])]
    return int(np.argmax(score))  # argmax returns the first (smallest) of ties


def _ridge_scorer(lambdas, kernel=lambda g: g):
    def scorer(gram, tr, va, ytr):
        k = kernel(gram)
        return [s.argmax(1) for s in _kernel_ridge(k[np.ix_(tr, tr)], np.eye(11)[ytr], k[np.ix_(va, tr)], lambdas)]
    return scorer


def ridge_scores(xf, yf, gf, xh, lambdas, weights=None):
    """Held-row class scores (h, 11) of the z-scored (optionally column-weighted) ridge, lambda by inner CV."""
    gram, n = _standard_gram(xf, xh, weights)
    best = _inner_pick(gram[:n, :n], yf, gf, _ridge_scorer(lambdas), lambdas)
    return _kernel_ridge(gram[:n, :n], np.eye(11)[yf], gram[n:, :n], [lambdas[best]])[0]


def ridge_fp(lambdas, weights=None):
    return lambda xf, yf, gf, xh: ridge_scores(xf, yf, gf, xh, lambdas, weights).argmax(1)


def _sq_dist(gram):
    d = np.diag(gram)
    return np.clip(d[:, None] + d[None] - 2 * gram, 0, None)


def _knn_scorer(ks):
    def scorer(gram, tr, va, ytr):
        order = np.argsort(_sq_dist(gram)[np.ix_(va, tr)], axis=1, kind='stable')
        out = []
        for k in ks:
            votes = np.zeros((len(va), 11))
            for r in range(min(k, len(tr))):  # nearer neighbours add a tiny tie-break bonus
                votes[np.arange(len(va)), ytr[order[:, r]]] += 1 + 1e-6 * (k - r)
            out.append(votes.argmax(1))
        return out
    return scorer


def knn_fp(ks):
    def fp(xf, yf, gf, xh):
        gram, n = _standard_gram(xf, xh)
        best = _inner_pick(gram[:n, :n], yf, gf, _knn_scorer(ks), ks)
        return _knn_scorer([ks[best]])(gram, np.arange(n), np.arange(n, len(gram)), yf)[0]
    return fp


def rbf_kernel_ridge_fp(gamma_times_d, lambdas):
    """RBF kernel exp(-gamma ||a-b||^2) on z-scored features, gamma = c / d for c in gamma_times_d."""
    grid = [(c, lam) for c in gamma_times_d for lam in lambdas]
    def scorer_for(d):
        def scorer(gram, tr, va, ytr):
            out = []
            for c in gamma_times_d:
                out += _ridge_scorer(lambdas, lambda g: np.exp(-c / d * _sq_dist(g)))(gram, tr, va, ytr)
            return out
        return scorer
    def fp(xf, yf, gf, xh):
        gram, n = _standard_gram(xf, xh); d = np.asarray(xf).shape[1]
        c, lam = grid[_inner_pick(gram[:n, :n], yf, gf, scorer_for(d), grid)]
        k = np.exp(-c / d * _sq_dist(gram))
        return _kernel_ridge(k[:n, :n], np.eye(11)[yf], k[n:, :n], [lam])[0].argmax(1)
    return fp


def pca_fp(k, inner):
    """Project onto the top-k principal components of the z-scored fitting rows, then call inner."""
    def fp(xf, yf, gf, xh):
        mu, sd = fit_scaler(np.asarray(xf, np.float64))
        zf = (np.asarray(xf, np.float64) - mu) / sd; zh = (np.asarray(xh, np.float64) - mu) / sd
        c = zf.mean(0); zf -= c; zh -= c
        values, vectors = np.linalg.eigh(zf @ zf.T)
        top = np.argsort(values)[::-1][:k]; s = np.sqrt(np.clip(values[top], 1e-12, None))
        u = vectors[:, top]
        return inner(u * s, yf, gf, (zh @ zf.T) @ u / s)
    return fp


def reconstruction_r2(x, target, groups, folds, lambdas):
    """Pooled out-of-fold R^2 of a linear ridge map x -> target (n, m); lambda by inner-CV squared error."""
    target = np.asarray(target, np.float64); pred = np.zeros_like(target)
    for tr, va in folds:
        gram, n = _standard_gram(x[tr], x[va]); y = np.zeros(n, int)
        inner = subject_folds(y + np.arange(n) % 2, groups[tr], INNER_FOLDS, INNER_SEED)  # labels unused
        err = np.zeros(len(lambdas))
        for itr, iva in inner:
            for j, s in enumerate(_kernel_ridge(gram[np.ix_(itr, itr)], target[tr][itr], gram[np.ix_(iva, itr)], lambdas)):
                err[j] += np.sum((s - target[tr][iva]) ** 2)
        best = lambdas[int(np.argmin(err))]
        pred[va] = _kernel_ridge(gram[:n, :n], target[tr], gram[n:, :n], [best])[0]
    rows = np.concatenate([va for _, va in folds])
    resid = np.sum((pred[rows] - target[rows]) ** 2); total = np.sum((target[rows] - target[rows].mean(0)) ** 2)
    return float(1 - resid / total)
