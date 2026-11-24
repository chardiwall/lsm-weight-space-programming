import numpy as np
import pytest
from lsm_conference.stats import discordant, mcnemar_exact, wilson


def test_mcnemar_exact_matches_pilot():
    assert mcnemar_exact(27, 15) == pytest.approx(0.08843, abs=1e-5)
    assert mcnemar_exact(25, 15) == pytest.approx(0.15386, abs=1e-5)
    assert mcnemar_exact(0, 0) == 1.0


def test_wilson_matches_pilot():
    lo, hi = wilson(139, 208)
    assert (lo, hi) == pytest.approx((0.60174, 0.72869), abs=1e-4)


def test_discordant_counts_each_side():
    a = np.array([1, 1, 0, 0, 1], bool)
    b = np.array([1, 0, 1, 1, 0], bool)
    assert discordant(a, b) == (2, 2)
    assert discordant(a, a) == (0, 0)
