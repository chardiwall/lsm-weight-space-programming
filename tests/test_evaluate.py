import numpy as np
from scipy.sparse import csr_matrix
from lsm_conference.evaluate import DevData, evaluate, fit_readout
from lsm_conference.probes import subject_folds
from lsm_conference.records import Graph, ModelConfig

LAM = [1e-3, 1e-2, .1, 1., 10.]
MODEL = ModelConfig(24, .03, .003, 1., 0., .002, .002, .001, .001, .02, 2)


def synthetic(seed=0, subjects=6, views=2, steps=60, channels=22):
    """Class c drives channels 2c, 2c+1 with Poisson events; one recording per class per subject."""
    rng = np.random.default_rng(seed); clips, durs, labels, subj = [], [], [], []
    for s in range(subjects):
        for c in range(11):
            for _ in range(views):
                x = np.zeros((steps, channels), np.float32)
                x[:, 2 * c:2 * c + 2] = rng.random((steps, 2)) < .3
                x += rng.random((steps, channels)) < .02
                clips.append(csr_matrix(x)); durs.append(steps)
            labels.append(c); subj.append(f'user{s:02d}')
    return DevData(clips, durs, np.array(labels), np.array(subj), views)


def graph(w_in_scale=1., seed=1):
    rng = np.random.default_rng(seed); exc = np.arange(24) < 19
    w_in = np.zeros((24, 22)); w_in[np.arange(22), np.arange(22)] = 2.   # channel i drives neuron i only
    w_rec = np.abs(rng.normal(0, .05, (24, 24))) * np.where(exc, 1, -1)[None]; np.fill_diagonal(w_rec, 0)
    return Graph(w_in * w_in_scale, w_rec, exc)


def folds(data):
    return subject_folds(data.labels, data.subjects, 3, 7)


def test_heldout_rows_do_not_change_fit():
    rng = np.random.default_rng(0); x = rng.normal(size=(66, 2, 5)); y = np.arange(66) % 11
    g = np.array([f's{i // 11}' for i in range(66)]); fit = np.arange(44)
    a = fit_readout(x, y, g, fit, LAM)
    x2 = x.copy(); x2[44:] = 1e6
    b = fit_readout(x2, y, g, fit, LAM)
    for u, v in zip(a, b):
        np.testing.assert_array_equal(u, v)


def test_silent_reservoir_scores_chance():
    d = synthetic(); r = evaluate(graph(0.), MODEL, d, folds(d), LAM, precision='float64')
    assert r.status == 'silent' and np.isfinite(r.cv_accuracy) and r.cv_accuracy <= .2
    assert r.rate_e_hz == 0 and r.silent_fraction == 1


def test_separable_data_and_determinism():
    d = synthetic(); f = folds(d)
    a = evaluate(graph(), MODEL, d, f, LAM, precision='float64')
    b = evaluate(graph(), MODEL, d, f, LAM, precision='float64')
    assert a.status == 'ok' and a.cv_accuracy >= .95
    assert a.cv_accuracy == b.cv_accuracy and a.predictions == b.predictions and a.weight_sha256 == b.weight_sha256
    assert len(a.per_class_recall) == 11 and a.rate_e_hz > 0
