import numpy as np
import pytest
from lsm_conference.features import pool_spikes, FilterAccumulator


def test_single_spike_integral_and_endpoint():
    out=pool_spikes(np.array([0.,1.]),np.array([[1],[1]]),1.,.02,1)
    assert out[0]==pytest.approx(.02*(1-np.exp(-50)))


def test_split_window_inside_step_and_streaming():
    t=np.array([0.,.7,1.]); s=np.array([[1],[0],[0]])
    f=pool_spikes(t,s,1.,.2,2)
    assert f[0]==pytest.approx(.2*(1-np.exp(-2.5))/.5)
    assert f[1]==pytest.approx(.2*(np.exp(-2.5)-np.exp(-5))/.5)
    acc=FilterAccumulator(1,1.,.2,2)
    for time,spikes in zip(t,s):acc.advance(time,spikes)
    np.testing.assert_allclose(acc.features(),f)


def test_padding_silence_and_per_sample_reset():
    a=pool_spikes(np.array([0.,.5]),np.array([[0,0],[1,0]]),1.,.2,4)
    b=pool_spikes(np.array([0.,.5,1.5]),np.array([[0,0],[1,0],[10,20]]),1.,.2,4)
    np.testing.assert_allclose(a,b)
    assert not pool_spikes(np.array([0.,1.]),np.zeros((2,2)),1.,.2,4).any()
