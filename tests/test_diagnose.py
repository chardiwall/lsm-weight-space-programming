import json

import numpy as np

from lsm_conference.diagnose import diagnostics, labels_of, predict, run_probes
from lsm_conference.program import network
from test_program import clip, program

R, V, W, MS = 22, 2, 2, 100
CHANCE = float(f'{2 / 22:.4g}')


def net(pops=2):
    sizes = np.full(pops, 500 // pops); sizes[0] += 500 - sizes.sum()
    pid = np.repeat(np.arange(pops), sizes)
    populations = [{'name': f'P{i}', 'excitatory': i == 0, 'refractory_s': .002} for i in range(pops)]
    return {'dt': .001, 'pool': 4, 'populations': populations, 'population': pid,
            'excitatory': pid == 0, 'refractory_s': np.full(500, .002),
            'w_in': np.zeros((500, 2048)), 'w_rec': np.zeros((500, 500)), 'delays': np.ones((500, 500), int),
            'readout': {'tau_r_s': .02, 'windows': W, 'views': V, 'view_ms': MS},
            'w_out': np.zeros((11, W * 500)), 'b_out': np.zeros(11)}


def data(bins=MS // 10):
    labels = np.repeat(np.arange(11), 2); subjects = np.array(['user01', 'user02'] * 11)
    out = {'features': np.zeros((R * V, W * 500)), 'counts': np.zeros((R * V, 500)),
           'binned': np.zeros((R * V, bins, 500), np.uint16)}
    probe = {'tail': np.zeros((11, bins + 50, 500), np.uint16), 'view_bins': bins, 'prefix_bins': 5,
             'history': np.zeros((22, 10, 500), np.uint16), 'history_control': np.zeros((22, 10, 500), np.uint16)}
    return out, labels, subjects, probe


def test_silent_network_gives_finite_diagnostics():
    out, labels, subjects, probe = data()
    d = diagnostics(net(), out, labels, subjects, probe)
    json.dumps(d, allow_nan=False)
    assert d['performance']['accuracy'] == CHANCE
    assert d['activity_health']['silent_fraction'] == {'P0': 1.0, 'P1': 1.0}
    assert d['memory']['decay_s_to_10pct']['P0'] is None and d['representation']['participation_ratio'] is None


def test_readout_attribution_ablation_balance_decay_history():
    n = net(); out, labels, subjects, probe = data()
    for r, c in enumerate(labels):
        out['features'][r * V:(r + 1) * V, c] = 1
    n['w_out'][np.arange(11), np.arange(11)] = 1
    n['w_in'][3, 1024 + 5 * 32 + 7] = 2
    n['w_rec'][1, 0], n['w_rec'][1, 450] = 2, -1
    out['counts'][:, [0, 450]] = 1
    probe['tail'][:, :12, 0] = 1
    probe['history'][0, 6, 0] = 1
    d = diagnostics(n, out, labels, subjects, probe)
    assert d['performance']['accuracy'] == 1 and d['performance']['top_confused'] == []
    assert d['memory']['accuracy_without_window'] == [CHANCE, 1.0]
    assert d['attribution']['accuracy_without_population'] == {'P0': CHANCE, 'P1': 1.0}
    top = d['attribution']['top_readout_neurons']
    assert len(top) == 50 and all(t['pushes_class'] == t['neuron'] for t in top[:11])
    three = next(t for t in top if t['neuron'] == 3)
    assert three['receptive_field'] == {'x': 7, 'y': 5, 'polarity': 1}
    assert d['activity_health']['recurrent_drive'] == {'excitatory': 20.0, 'inhibitory': 10.0, 'ratio': 2.0}
    assert d['memory']['decay_s_to_10pct']['P0'] == .03
    h = d['memory']['history_difference_spikes_per_neuron']
    assert np.isclose(h['reservoir'], 1 / (11 * 500), rtol=1e-3) and h['w_rec_zero'] == 0


def test_size_with_eight_populations_and_long_views():
    n = net(8); n['readout'].update(windows=8, view_ms=2000); n['w_out'] = np.random.default_rng(0).random((11, 4000))
    out, labels, subjects, probe = data(200)
    out['features'] = np.random.default_rng(1).random((R * V, 4000))
    text = json.dumps(diagnostics(n, out, labels, subjects, probe))
    assert len(text) < 80000


def test_unique_population_labels():
    n = net(2); n['populations'][1]['name'] = 'P0'
    assert labels_of(n) == ['P0_0', 'P0_1']


def test_probes_run_through_the_runner():
    src = program(); n = network(src, 1)
    labels = np.repeat(np.arange(11), 1)
    clips = [clip(20, [(1, c)]) for c in range(11)]
    p = run_probes(src, 1, n, clips, labels)
    assert p['tail'].shape == (11, 52, 500) and p['history'].shape == p['history_control'].shape == (22, 2, 500)
    assert p['prefix_bins'] == 1
    assert predict(n, np.zeros((11, 1000)), 1).tolist() == [0] * 11
