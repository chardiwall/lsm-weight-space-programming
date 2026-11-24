import numpy as np
from scipy.sparse import csr_matrix
from lsm_conference.baselines import GRID, calibrate_g_in, input_features, pick_t, scaled, t_grid
from lsm_conference.records import Graph


def graph():
    rng = np.random.default_rng(0); exc = np.arange(10) < 8
    w = np.abs(rng.normal(size=(10, 10))) * np.where(exc, 1, -1)[None]; np.fill_diagonal(w, 0)
    return Graph(rng.uniform(0, 1, (10, 4)), w, exc)


def test_grid_has_25_distinct_points():
    pts = t_grid()
    assert len(pts) == 25 == len(set(pts)) and set(GRID) == {0.5, 0.75, 1, 1.5, 2}


def test_ties_go_to_point_nearest_unit():
    res = [((2, 2), .8), ((1, 1.5), .8), ((0.5, 1), .7), ((1.5, 1), .8)]
    assert pick_t(res) in ((1, 1.5), (1.5, 1))
    assert pick_t(res) == pick_t(res) == (1, 1.5)          # equal distance: earlier evaluation wins
    assert pick_t([((1, 1), .5), ((2, 2), .9)]) == (2, 2)


def test_t_rec_is_scalar_multiple_of_o():
    o = graph(); t = scaled(o, 1.5, 0.75)
    np.testing.assert_array_equal(t.w_rec, o.w_rec * 0.75)
    np.testing.assert_array_equal(t.w_in, o.w_in * 1.5)


def test_calibration_lands_in_band():
    g, hist = calibrate_g_in(lambda g: g, lambda g: 10 * g ** 2, 5, 50)   # rate = 10 g^2 Hz
    assert 5 <= 10 * g ** 2 <= 50 and len(hist) >= 1
    g, _ = calibrate_g_in(lambda g: g, lambda g: 1e-3 * g, 5, 50)        # needs a large gain
    assert 5 <= 1e-3 * g <= 50


def test_input_features_windows_and_log():
    c = csr_matrix(np.array([[1, 0], [0, 2], [3, 0], [0, 0]], np.float32))
    x = input_features([c, c], 2, 2, 'count')
    assert x.shape == (1, 2, 4)
    np.testing.assert_array_equal(x[0, 0], [1, 2, 3, 0])   # window-major: (window, channel)
    np.testing.assert_allclose(input_features([c, c], 2, 2, 'log1p'), np.log1p(x))
