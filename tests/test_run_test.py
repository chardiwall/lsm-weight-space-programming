import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
from run_test import main  # noqa: E402


def test_refuses_before_unlock(tmp_path):
    (tmp_path / 'DVSGesture/ibmGestureTest/user24_led').mkdir(parents=True)
    with pytest.raises(RuntimeError, match='test release sealed'):
        main(['--dvs-root', str(tmp_path), '--repo', str(Path(__file__).parents[1]), '--run-root', str(tmp_path),
              '--dev-cache', str(tmp_path / 'none.npz'), '--out', str(tmp_path / 'out')])
    assert not (tmp_path / 'out').exists()


def test_scoring_requires_every_candidate_before_decoding(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    import run_test

    protocol = tmp_path / 'protocol'
    protocol.mkdir()
    spec = Path(__file__).parents[1] / 'protocol/reservoir.json'
    frozen = json.loads((spec.parent / 'frozen.json').read_text())
    (protocol / 'frozen.json').write_text(json.dumps(frozen))
    monkeypatch.setattr(run_test, 'load_test_release', lambda *a: [])
    monkeypatch.setattr(run_test, 'load_dev', lambda *a: (SimpleNamespace(), None))
    monkeypatch.setattr(run_test, 'graphs', lambda *a: {'O': None, 'T': None})
    archive = tmp_path / 'archive.tar.gz'
    archive.write_bytes(b'fake test archive')
    with pytest.raises(ValueError, match='incomplete candidates'):
        main(['--dvs-root', str(tmp_path), '--repo', str(tmp_path), '--run-root', str(tmp_path),
              '--dev-cache', str(tmp_path / 'dummy'), '--out', str(tmp_path / 'out'),
              '--spec', str(spec), '--test-archive', str(archive)])
    assert not (tmp_path / 'out' / 'test_predictions.csv').exists()


def test_single_use_publishes_complete_predictions(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    import numpy as np
    import run_test

    repo = Path(__file__).parents[1]
    protocol = tmp_path / 'protocol'
    protocol.mkdir()
    frozen = json.loads((repo / 'protocol/frozen.json').read_text())
    frozen['seeds'] = [1]
    (protocol / 'frozen.json').write_text(json.dumps(frozen))
    split_text = (repo / 'protocol/splits.json').read_text()
    (protocol / 'splits.json').write_text(split_text)
    names = [Path(n) for n in json.loads(split_text)['recordings']]
    data = SimpleNamespace(clips=[], durations_ms=[], labels=np.array([int(n.stem) for n in names]),
                           subjects=np.array([n.parent.name.split('_')[0] for n in names]), views=4)
    paths = [tmp_path / 'user24_led' / f'{i}.npy' for i in range(11)]
    monkeypatch.setattr(run_test, 'TEST_RECORDINGS', 11)
    monkeypatch.setattr(run_test, 'TEST_SUBJECTS', {'user24'})
    monkeypatch.setattr(run_test, 'load_test_release', lambda *a: paths)
    monkeypatch.setattr(run_test, 'load_dev', lambda *a: (data, None))
    monkeypatch.setattr(run_test, 'graphs', lambda *a: dict.fromkeys(run_test.ARMS))
    opened = []
    monkeypatch.setattr(run_test.np, 'load', lambda p, **kw: opened.append(p))
    monkeypatch.setattr(run_test, 'encode', lambda *a: (None, [None], [1], None))
    monkeypatch.setattr(run_test, 'features', lambda clips, *a: np.zeros((len(clips), 4, 1)))
    monkeypatch.setattr(run_test, 'fit_readout', lambda *a: (0, 1, np.zeros((1, 11)), 0, 0))
    archive = tmp_path / 'archive.tar.gz'
    archive.write_bytes(b'fake test archive')
    out = tmp_path / 'output'
    args = ['--dvs-root', str(tmp_path), '--repo', str(tmp_path), '--run-root', str(tmp_path),
            '--dev-cache', str(tmp_path / 'dummy'), '--out', str(out), '--spec', str(repo / 'protocol/reservoir.json'),
            '--test-archive', str(archive)]
    main(args)
    assert opened == paths
    assert len((out / 'test_predictions.csv').read_text().splitlines()) == 1 + 11 * len(run_test.ARMS)
    from analyze import load
    assert load(out / 'test_predictions.csv')[2] == [1]
    with pytest.raises(FileExistsError, match='already started'):
        main(args + ['--out', str(tmp_path / 'other_output')])
    assert opened == paths


def test_graph_preflight_matches_selected_weights_to_the_ledger(tmp_path):
    import json
    from dataclasses import replace

    import numpy as np
    from lsm_conference.baselines import scaled, t_grid
    from lsm_conference.evaluate import weight_sha256
    from lsm_conference.reservoir import ReservoirSpec, edge_table, make_reservoir
    from run_test import ARMS, graphs

    spec = replace(ReservoirSpec.from_json(Path(__file__).parents[1] / 'protocol/reservoir.json'),
                   n=50, grid=(5, 5, 2), n_excitatory=40, g_in=.2)
    rates = np.ones(2048)
    graph = make_reservoir(spec, rates, 1)
    model = spec.model()
    hash_ = weight_sha256(graph, model)
    base = tmp_path / '1'
    base.mkdir()
    (base / 'calibration.json').write_text(json.dumps({'g_in': .2}))
    for arm in ARMS:
        directory = base / arm
        directory.mkdir()
        if arm == 'O':
            selected = {'index': 0}
            rows = [{'index': 0, 'weight_sha256': hash_}]
        elif arm == 'T':
            selected = {'w_in': 1., 'w_rec': 1.}
            rows = [{'index': i, 'params': {'w_in': x, 'w_rec': y}, 'cv_accuracy': .6,
                     'weight_sha256': weight_sha256(scaled(graph, x, y), model)}
                    for i, (x, y) in enumerate(t_grid())]
        else:
            selected = {'index': -1, 'cv_accuracy': .6, 'budget': 1, 'start': 'T'}
            rows = [{'index': 0, 'cv_accuracy': .5}]
            np.save(directory / 'selected_cum.npy', np.ones(len(edge_table(graph))))
        (directory / 'selected.json').write_text(json.dumps(selected))
        (directory / 'ledger.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    assert set(graphs(tmp_path, 1, spec, rates, 1)) == set(ARMS)
    np.save(base / 'L/selected_cum.npy', np.full(len(edge_table(graph)), 1.1))
    with pytest.raises(ValueError, match='selected weight hash'):
        graphs(tmp_path, 1, spec, rates, 1)
