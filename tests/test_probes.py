import numpy as np
import pytest
from lsm_conference.probes import (grouped_cv, knn_fp, pca_fp, rbf_kernel_ridge_fp, reconstruction_r2,
                                   ridge_fp, subject_folds)

LAM = [1e-3, 1e-2, .1, 1., 10.]


def xor(n=600, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, size=(n, 2)); y = ((x[:, 0] > 0) ^ (x[:, 1] > 0)).astype(int)
    groups = np.array([f's{i % 10}' for i in range(n)])
    return x, y, groups


def test_folds_keep_subjects_apart_and_cover_rows():
    _, y, g = xor()
    folds = subject_folds(y, g, 5, 20261124)
    assert sorted(np.concatenate([va for _, va in folds]).tolist()) == list(range(len(y)))
    for tr, va in folds:
        assert not set(g[tr]) & set(g[va])


def test_knn_beats_ridge_on_xor():
    x, y, g = xor(); folds = subject_folds(y, g, 5, 1)
    assert grouped_cv(knn_fp((1, 5, 15)), x, y, g, folds) >= 0.9
    assert grouped_cv(ridge_fp(LAM), x, y, g, folds) <= 0.6
    assert grouped_cv(rbf_kernel_ridge_fp((10., 100.), LAM), x, y, g, folds) >= 0.9


def test_pca_fitted_on_fitting_rows_only():
    x, y, g = xor(200)
    seen = {}
    def inner(xf, yf, gf, xh):
        seen['fit'] = xf.copy(); return np.zeros(len(xh), int)
    big = np.hstack([x, np.zeros((len(x), 3))])
    held = np.zeros(len(x), bool); held[:50] = True
    big[held, 2:] = 1e6           # held rows carry huge values in otherwise-constant columns
    pca_fp(2, inner)(big[~held], y[~held], g[~held], big[held])
    assert np.abs(seen['fit']).max() < 1e3   # projection learned without held rows


def test_reconstruction_r2():
    rng = np.random.default_rng(3); x = rng.normal(size=(500, 20))
    g = np.array([f's{i % 10}' for i in range(500)]); y = np.arange(500) % 2
    folds = subject_folds(y, g, 5, 2)
    linear = x @ rng.normal(size=(20, 3))
    independent = rng.normal(size=(500, 3))
    assert reconstruction_r2(x, linear, g, folds, LAM) == pytest.approx(1, abs=0.02)
    assert reconstruction_r2(x, independent, g, folds, LAM) == pytest.approx(0, abs=0.1)


def test_column_weights_survive_fit_scaling():
    # a zero-weight noise block must be ignored: same predictions as ridge on the signal block alone
    rng = np.random.default_rng(4); n = 330
    y = np.arange(n) % 11; g = np.array([f's{i % 6}' for i in range(n)])
    signal = np.eye(11)[y] + rng.normal(0, .8, (n, 11)); noise = rng.normal(size=(n, 200))
    x = np.hstack([signal, noise]); w = np.r_[np.ones(11), np.zeros(200)]
    a = ridge_fp(LAM, w)(x[:220], y[:220], g[:220], x[220:])
    b = ridge_fp(LAM)(signal[:220], y[:220], g[:220], signal[220:])
    np.testing.assert_array_equal(a, b)


def test_reconstruction_predictions_exclude_outer_held_labels():
    from lsm_conference.probes import input_score_pairs

    x, y, g = xor(100)
    tr, va = subject_folds(y, g, 5, 2)[0]
    changed = y.copy()
    changed[va] = 1 - changed[va]
    train, held = input_score_pairs(x, y, g, tr, va, LAM)
    new_train, new_held = input_score_pairs(x, changed, g, tr, va, LAM)
    np.testing.assert_array_equal(train, new_train)
    np.testing.assert_array_equal(held, new_held)
    assert np.std(train) > 0
