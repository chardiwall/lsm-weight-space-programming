"""Readout probes for A2 (compression vs readout limit), all subject-grouped and leakage-free.

A fit-predict function has the signature fp(x_fit (n,d), y_fit (n,), g_fit (n,), x_held (h,d)) -> (h,) labels.
Scalers, PCA bases and hyperparameters are learned from the fitting rows only. Hyperparameters are chosen by
inner 4-fold subject-grouped CV on the fitting rows (ties to the smaller value). All work goes through
Gram matrices keep the ridge solve in sample space, including for 160,000 input features.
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


def _inner_folds(y, g):
    # Small learning-curve subsets can have fewer class-complete folds.
    for k in range(min(INNER_FOLDS, len(set(g))), 1, -1):
        try:
            return subject_folds(y, g, k, INNER_SEED)
        except ValueError:
            continue
    return []


def _inner_pick(x, y, g, scorer, grid, weights=None, pca_width=None):
    score = np.zeros(len(grid))
    for tr, va in _inner_folds(y, g):
        gram, n = _probe_gram(x[tr], x[va], weights, pca_width)
        fit, held = np.arange(n), np.arange(n, len(gram))
        score += [np.sum(p == y[va]) for p in scorer(gram, fit, held, y[tr])]
    return int(np.argmax(score))


def _ridge_scorer(lambdas, kernel=lambda g: g):
    def scorer(gram, tr, va, ytr):
        k = kernel(gram)
        return [s.argmax(1) for s in _kernel_ridge(k[np.ix_(tr, tr)], np.eye(11)[ytr], k[np.ix_(va, tr)], lambdas)]
    return scorer


def ridge_scores(xf, yf, gf, xh, lambdas, weights=None, *, pca_width=None):
    """Held-row class scores (h, 11) of the z-scored (optionally column-weighted) ridge, lambda by inner CV."""
    best = _inner_pick(xf, yf, gf, _ridge_scorer(lambdas), lambdas, weights, pca_width)
    gram, n = _probe_gram(xf, xh, weights, pca_width)
    return _kernel_ridge(gram[:n, :n], np.eye(11)[yf], gram[n:, :n], [lambdas[best]])[0]


def ridge_fp(lambdas, weights=None, *, pca_width=None):
    return lambda xf, yf, gf, xh: ridge_scores(xf, yf, gf, xh, lambdas, weights, pca_width=pca_width).argmax(1)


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
        best = _inner_pick(xf, yf, gf, _knn_scorer(ks), ks)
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
        c, lam = grid[_inner_pick(xf, yf, gf, scorer_for(d), grid)]
        k = np.exp(-c / d * _sq_dist(gram))
        return _kernel_ridge(k[:n, :n], np.eye(11)[yf], k[n:, :n], [lam])[0].argmax(1)
    return fp


def _project(xf, xh, width):
    mu, sd = fit_scaler(np.asarray(xf, np.float64))
    zf = (xf - mu) / sd
    zh = (xh - mu) / sd
    center = zf.mean(0)
    zf -= center
    zh -= center
    values, vectors = np.linalg.eigh(zf @ zf.T)
    top = np.argsort(values)[::-1][:min(width, len(xf) - 1, xf.shape[1])]
    scales = np.sqrt(np.clip(values[top], 1e-12, None))
    basis = vectors[:, top]
    return basis * scales, (zh @ zf.T) @ basis / scales


def _probe_gram(xf, xh, weights, pca_width):
    if pca_width is not None:
        xf, xh = _project(xf, xh, pca_width)
    return _standard_gram(xf, xh, weights)


def pca_fp(k, inner):
    """Wrap a fixed readout; use ridge_fp(..., pca_width=k) for nested ridge tuning."""
    def fp(xf, yf, gf, xh):
        fit, held = _project(xf, xh, k)
        return inner(fit, yf, gf, held)
    return fp


def input_score_pairs(x, y, groups, tr, va, lambdas):
    """Build teacher targets using only subjects in tr. Return targets for tr and va."""
    folds = _inner_folds(y[tr], groups[tr])
    if not folds:
        raise ValueError('input reconstruction requires at least two class-complete fitting groups')
    fit = np.empty((len(tr), 11))
    for a, b in folds:
        fit[b] = ridge_scores(x[tr[a]], y[tr[a]], groups[tr[a]], x[tr[b]], lambdas)
    return fit, ridge_scores(x[tr], y[tr], groups[tr], x[va], lambdas)


def reconstruction_r2(x, target, groups, folds, lambdas, *, labels=None):
    """Pooled held-out R². Target can supply fold-local fitting and validation scores."""
    pairs = target if callable(target) else lambda tr, va: (target[tr], target[va])
    predictions, held_targets = [], []
    for tr, va in folds:
        n = len(tr)
        y = labels[tr] if labels is not None else np.arange(n) % 2
        err = np.zeros(len(lambdas))
        for a, b in _inner_folds(y, groups[tr]):
            # One fitting subject cannot generate cross-fitted teacher targets.
            if callable(target) and len(set(groups[tr[a]])) < 2:
                continue
            tf, th = pairs(tr[a], tr[b])
            gram, k = _standard_gram(x[tr[a]], x[tr[b]])
            estimates = _kernel_ridge(gram[:k, :k], tf, gram[k:, :k], lambdas)
            err += [np.sum((estimate - th) ** 2) for estimate in estimates]
        tf, th = pairs(tr, va)
        gram, _ = _standard_gram(x[tr], x[va])
        best = lambdas[int(np.argmin(err))]
        predictions.append(_kernel_ridge(gram[:n, :n], tf, gram[n:, :n], [best])[0])
        held_targets.append(th)
    actual = np.concatenate(held_targets)
    resid = np.sum((np.concatenate(predictions) - actual) ** 2)
    total = np.sum((actual - actual.mean(0)) ** 2)
    return float(1 - resid / total) if total else None
