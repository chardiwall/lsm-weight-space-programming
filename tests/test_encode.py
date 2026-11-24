import numpy as np
import pytest
from lsm_conference.encode import encode


def raw(rows):
    return np.array(rows, dtype=np.float64)   # (events, 4): x, y, p, t in ms (Tonic DVSGesture .npy)


def test_channels_polarity_and_arrival():
    # 6 s recording: an ON event at (4,0) t=0.5 ms, an OFF event at (4,0) t=0.5 ms, a late event at 5999 ms
    r = raw([[4, 0, 1, 0.5], [4, 0, 0, 0.5], [127, 127, 1, 5999.]])
    frames, clips, durations, _ = encode(r, 4, 16, 2000, 4)
    assert frames.shape == (16 * 2048,)
    first = clips[0].toarray()
    assert first.shape == (2000, 2048)
    assert first[0, 2] == 1 and first[0, 3] == 1      # ON even, OFF odd; times rebased to the first event
    assert first.sum() == 2 and np.all(first >= 0)     # no negative input for OFF events
    assert len(clips) == 4 and durations == [2000, 2000, 2000, 2000]


def test_rejects_bad_polarity():
    with pytest.raises(ValueError):
        encode(raw([[0, 0, 2, 0.]]), 4, 16, 2000, 4)
