import numpy as np
import pytest
from lsm_conference.analysis import hierarchical_bootstrap, holm, paired_difference, verdict


def table():
    # correct[seed, recording] for arms L and T; subjects index recordings
    subjects = np.array(['a', 'a', 'b', 'b', 'c', 'c'])
    L = np.array([[1, 1, 1, 0, 1, 0], [1, 0, 1, 1, 1, 0]], bool)
    T = np.array([[1, 0, 0, 0, 1, 0], [0, 0, 1, 1, 0, 0]], bool)
    return L, T, subjects


def test_paired_difference_by_hand():
    L, T, s = table()
    # L: (4/6 + 4/6)/2 = 0.6667 ; T: (2/6 + 2/6)/2 = 0.3333 ; difference 33.33 points
    assert paired_difference(L, T) == pytest.approx(100 / 3)


def test_bootstrap_deterministic_and_brackets_estimate():
    L, T, s = table()
    a = hierarchical_bootstrap(L, T, s, n=2000, seed=20261124)
    b = hierarchical_bootstrap(L, T, s, n=2000, seed=20261124)
    assert a == b and a['lo'] <= a['estimate'] <= a['hi']
    assert 0 <= a['p_one_sided'] <= 1


def test_holm():
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_verdict_rule():
    assert verdict(3.5, 0.2) == 'success'
    assert verdict(3.5, -0.1) == 'inconclusive'
    assert verdict(2.9, 1.0) == 'negative'
