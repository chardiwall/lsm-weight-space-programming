import numpy as np
import pytest
from lsm_conference.records import EventSample
from lsm_conference.events import relative_times, visual_channel, quantize, arrival_counts


def test_precision_multiplicity_and_late_boundary():
    s = EventSample('a', 'g', 'train', np.array([10**15,10**15+1,10**15+1]),
                    np.array([0,0,0]), 1e-6, 10**15, 2e-6, 0)
    np.testing.assert_array_equal(relative_times(s), [0,1e-6,1e-6])
    times, channels, late = quantize(s, 2e-6)
    np.testing.assert_array_equal(times, [0,2e-6,2e-6])
    assert late == 2
    assert arrival_counts(times, channels, 2e-6, 1)[0] == 2


def test_channels_and_empty_sequence():
    assert visual_channel(np.array([1,1]), np.array([2,2]), np.array([True,False]),4).tolist() == [18,19]
    s = EventSample('a','g','train',np.array([],dtype=np.int64),np.array([],dtype=np.int64),1e-6,0,1.,0)
    assert len(quantize(s,.001)[0]) == 0


def test_fractional_tick_quantum_is_causal():
    s = EventSample('a','g','train',np.array([0,1,2,3]),np.zeros(4,dtype=np.int64),.1,0,1.,0)
    times, _, _ = quantize(s,.15)
    np.testing.assert_allclose(times,[0,.15,.3,.3])
    assert np.all(times >= relative_times(s))


def test_out_of_window_source_rejected():
    s = EventSample('a','g','train',np.array([1]),np.array([0]),1.,0,1.,0)
    with pytest.raises(ValueError,match='window'):
        quantize(s,.1)


def test_native_float_exact_grid_boundary_stays_aligned():
    s=EventSample('a','g','train',np.array([0]),np.array([0]),1.,0,1.,0,
                  native_times_s=np.array([.1]))
    assert quantize(s,.1)[0][0] == .1
