# Ported from lsm-search tests/test_lif.py (owner's code, no licence file).
import numpy as np
import pytest
from scipy.integrate import quad
from lsm_conference.lif import decay_coefficients, advance
from lsm_conference.records import ModelConfig


@pytest.mark.parametrize('tm,ts', [(.02, .005), (.02, .02), (.02, .02000000001), (.001, .5), (.5, .001)])
def test_coefficients_match_convolution(tm, ts):
    dt = .001
    bm, bs, c = decay_coefficients(dt, tm, ts)
    expected = quad(lambda t: np.exp(-(dt - t) / tm) * np.exp(-t / ts) / tm, 0, dt)[0]
    assert c == pytest.approx(expected, rel=1e-10)
    assert bm == pytest.approx(np.exp(-dt / tm))
    assert bs == pytest.approx(np.exp(-dt / ts))


def test_passive_decay_and_sign():
    cfg = ModelConfig(1, .02, .005, 1., 0., .002, .002, .001, .001, .02, 4)
    v, i = advance(np.array([1.]), np.array([-1.]), .001, cfg)
    assert v[0] < np.exp(-.001 / .02)
    assert i[0] == pytest.approx(-np.exp(-.001 / .005))


def test_zero_refractory_rejected():
    with pytest.raises(ValueError):
        ModelConfig(1, .02, .005, 1., 0., .002, 0., .001, .001, .02, 4)
