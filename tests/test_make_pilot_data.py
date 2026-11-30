import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
from make_pilot_data import l1_stats, pilot_document, render_card  # noqa: E402


def records(per=30):
    return [{'path': f'user{s:02d}_lab/{c}.npy', 'subject': f'user{s:02d}', 'label': c}
            for s in range(per) for c in range(11)]


def test_pilot_is_stratified_deterministic_and_hashed():
    a, b = pilot_document(records()), pilot_document(records())
    assert a == b and len(a['recordings']) == 220 and len(set(a['recordings'])) == 220
    labels = [int(Path(p).stem) for p in a['recordings']]
    assert np.bincount(labels).tolist() == [20] * 11
    assert len(a['sha256']) == 64


def raw(times_ms, polarity, x=0, y=0):
    n = len(times_ms)
    return np.column_stack([np.full(n, x), np.full(n, y), polarity, times_ms]).astype(float)


def test_l1_stats_by_hand():
    s = l1_stats([raw([0., 10., 99.], [1, 0, 1], x=4, y=8), raw([5., 30.], [0, 0], x=127, y=127)])
    assert s['recordings'] == 2
    assert np.allclose(s['duration_s'], [.026, .063, .1])
    assert s['events_per_recording'] == [2, 2.5, 3]
    assert np.isclose(s['on_fraction'], .4)
    occ = np.array(s['occupancy_per_10k'])
    assert occ.shape == (2, 32, 32) and occ[1, 2, 1] == 10000 and occ[0, 31, 31] == 6667 and occ[0, 2, 1] == 3333
    assert s['rate_50ms_hz'][0] == 40


def test_card_keeps_prose_and_replaces_statistics():
    card = 'intro\n## Statistics (L1)\nold\n'
    out = render_card(card, l1_stats([raw([0., 1.], [1, 0])]))
    assert out.startswith('intro\n## Statistics (L1)\n') and 'old' not in out and 'ON fraction' in out
