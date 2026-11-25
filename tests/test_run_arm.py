"""Dry run of every development arm at N = 50, B = 5 on a synthetic DVS-like tree (PLAN B6)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
from run_arm import main  # noqa: E402
from lsm_conference.splits import development_records, splits_document  # noqa: E402


def tree(root):
    rng = np.random.default_rng(0)
    for s in range(1, 7):
        d = root / f'user{s:02d}_led'; d.mkdir(parents=True)
        for c in range(11):
            n = 3000; t = np.sort(rng.uniform(0, 2500, n))
            x = np.where(rng.random(n) < .7, 8 * c + rng.integers(0, 8, n), rng.integers(0, 128, n))
            np.save(d / f'{c}.npy', np.column_stack([x, rng.integers(0, 128, n), rng.integers(0, 2, n), t]))
    return root


def test_dry_run_all_arms(tmp_path):
    train = tree(tmp_path / 'ibmGestureTrain')
    spec = json.loads((Path(__file__).parents[1] / 'protocol/reservoir.json').read_text())
    spec.update(n=50, grid=[5, 5, 2], n_excitatory=40)
    (tmp_path / 'spec.json').write_text(json.dumps(spec))
    (tmp_path / 'splits.json').write_text(json.dumps(splits_document(development_records(train))))
    common = ['--seed', '1', '--budget', '5', '--run-root', str(tmp_path / 'runs'), '--local', str(tmp_path),
              '--train-root', str(train), '--spec', str(tmp_path / 'spec.json'), '--splits', str(tmp_path / 'splits.json')]
    for arm in ('O', 'T', 'C', 'R', 'H'):
        main(['--arm', arm] + common)
    runs = tmp_path / 'runs/1'
    cal = json.loads((runs / 'calibration.json').read_text()); assert 5 <= cal['history'][-1][1] <= 50
    assert sum(1 for _ in open(runs / 'T/ledger.jsonl')) == 25
    for arm in ('C', 'R', 'H'):
        rows = [json.loads(l) for l in open(runs / arm / 'ledger.jsonl')]
        assert len(rows) == 5 and all(r['status'] in ('ok', 'silent') for r in rows)
        sel = json.loads((runs / arm / 'selected.json').read_text())
        assert sel['cv_accuracy'] >= json.loads((runs / 'T/selected.json').read_text())['cv_accuracy']
    import threading, time
    def fake_llm():   # stands in for scripts/run_llm_arm.sh: one valid patch, then no patch
        for i, write in enumerate((lambda d: (d / 'patch.json').write_text(
                '{"ops": [{"select": {"class_pair": "EE"}, "mult": 1.3}], "rationale": "t"}'),
                lambda d: (d / 'nopatch').write_text(''))):
            d = runs / 'L/work' / f'turn-{i:03d}'
            while not (d / 'request').exists():
                time.sleep(.05)
            write(d)
    th = threading.Thread(target=fake_llm); th.start()
    main(['--arm', 'L'] + common[:2] + ['--budget', '2'] + common[4:]); th.join()
    rows = [json.loads(l) for l in open(runs / 'L/ledger.jsonl')]
    assert [r['status'] for r in rows] == ['ok', 'invalid']
    assert 'evaluation 2 of 2' in (runs / 'L/work/turn-001/PROMPT.md').read_text()
    main(['--arm', 'input'] + common)
    assert json.loads((runs / 'input/selected.json').read_text())['cv_accuracy'] > 1 / 11


def test_wrong_development_listing_never_decodes_recordings(tmp_path, monkeypatch):
    import pytest

    train = tree(tmp_path / 'approved')
    split = tmp_path / 'splits.json'
    split.write_text(json.dumps(splits_document(development_records(train))))
    other = tmp_path / 'ibmGestureTest'
    payload = other / 'user24_led' / '0.npy'
    payload.parent.mkdir(parents=True)
    payload.write_bytes(b'fake recording')
    monkeypatch.setattr(np, 'load', lambda *a, **k: pytest.fail('recording read before split validation'))
    with pytest.raises(ValueError, match='development listing'):
        main(['--arm', 'O', '--seed', '1', '--run-root', str(tmp_path / 'runs'),
              '--local', str(tmp_path), '--train-root', str(other), '--splits', str(split)])
