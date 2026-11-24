import numpy as np
import pytest
from scipy.sparse import csr_matrix
from lsm_conference.dynamics import history_difference, jitter_clip, pairwise_correlation, reliability
from lsm_conference.records import ModelConfig

H = .001


def test_reliability_one_for_identical_repeats():
    x = np.random.default_rng(0).normal(size=(5, 40))
    assert reliability(x, x) == pytest.approx(1)
    assert reliability(x, -x) == pytest.approx(-1)


def test_correlation_of_identical_and_silent_neurons():
    s = np.zeros((100, 3), bool); s[::7, 0] = s[::7, 1] = True
    assert pairwise_correlation(s, 10) == pytest.approx(1)
    assert pairwise_correlation(np.zeros((100, 3), bool), 10) is None


def test_jitter_keeps_event_count_inside_window():
    c = csr_matrix(np.eye(50, 4, dtype=np.float32)); j = jitter_clip(c, 1., np.random.default_rng(0))
    assert j.shape == c.shape and j.sum() == c.sum()


@pytest.mark.parametrize('tm,ts', [(.03, .003), (.02, .02)])
def test_history_difference_matches_homogeneous_solution(tm, ts):
    model = ModelConfig(1, tm, ts, 1., 0., .002, .002, H, H, .02, 1)
    pa = np.zeros((50, 1)); pa[0] = .3
    pb = np.zeros((50, 1)); pb[0] = .1
    suffix = np.zeros((30, 1)); suffix[[3, 11]] = .05
    d = history_difference(pa, pb, suffix, np.zeros((1, 1)), model)
    t = 80 * H; a = .2
    exact = a * (t / tm * np.exp(-t / tm) if tm == ts else ts / (ts - tm) * (np.exp(-t / ts) - np.exp(-t / tm)))
    assert d[0] == pytest.approx(exact, abs=1e-8) and abs(d[0]) > 1e-4
