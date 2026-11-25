import numpy as np
import pytest
from lsm_conference.geometry import effective_rank, participation_ratio, scatter_ratio


def test_pr_counts_equal_variance_dimensions():
    x = np.random.default_rng(0).normal(size=(5000, 10))
    assert participation_ratio(x) == pytest.approx(10, abs=0.5)
    assert effective_rank(x) == pytest.approx(10, abs=0.5)


def test_pr_one_for_one_dominant_direction():
    rng = np.random.default_rng(1)
    x = np.outer(rng.normal(size=2000), rng.normal(size=20)) * 100 + rng.normal(size=(2000, 20)) * 1e-3
    assert participation_ratio(x) == pytest.approx(1, abs=0.05)


def test_constant_input_gives_none():
    x = np.ones((50, 4))
    assert participation_ratio(x) is None and effective_rank(x) is None
    assert scatter_ratio(x, np.arange(50) % 2) is None


def test_scatter_ratio_separates_classes():
    rng = np.random.default_rng(2); y = np.arange(400) % 2
    far = rng.normal(size=(400, 3)) + 10 * y[:, None]
    near = rng.normal(size=(400, 3))
    assert scatter_ratio(far, y) > 10 > scatter_ratio(near, y)


def test_euclidean_separation_reports_within_and_between_classes():
    from lsm_conference.geometry import class_distances

    x = np.array([[0., 0.], [3., 4.], [0., 4.]])
    assert class_distances(x, [0, 0, 1]) == {'within_class': 5., 'between_class': 3.5}
