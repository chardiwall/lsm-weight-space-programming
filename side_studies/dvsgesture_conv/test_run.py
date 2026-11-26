"""run.py pipeline on a tiny synthetic development set: no label leakage into the conv layer, caches, and every liquid
calibrating and predicting. 4 subjects x 11 classes, 2 views of 60 ms, 500-neuron liquids."""
import json

import numpy as np
import pytest
from scipy.sparse import csr_matrix

import run
from lsm_conference.evaluate import DevData
from lsm_conference.reservoir import ReservoirSpec


@pytest.fixture(scope='module')
def toy():
    rng, r, v, t = np.random.default_rng(0), 44, 2, 60
    clips = [csr_matrix((rng.random((t, 2048)) < .02).astype(np.float32)) for _ in range(r * v)]
    data = DevData(clips, [60.] * r * v, np.tile(np.arange(11), 4), np.repeat([f'u{i}' for i in range(4)], 11), v)
    return data, np.arange(33), np.arange(33, 44)


@pytest.fixture(autouse=True)
def small(monkeypatch):
    import lsm_conference.evaluate as ev
    monkeypatch.setitem(run.SIZES, 500, (10, 10, 5))
    monkeypatch.setattr(run, 'LAMBDAS', [.1, 1.])
    monkeypatch.setattr(ev, 'INNER_FOLDS', 3)


def test_conv_sees_fitting_views_only_and_is_cached(toy, tmp_path, monkeypatch):
    data, tr, _ = toy
    seen, train = [], run.train
    monkeypatch.setattr(run, 'train', lambda c, y, s: seen.append((len(c), set(y.tolist()))) or train(c, y, s, epochs=2))
    conv, rates = run.conv_dev(data, tr, 0, tmp_path)
    assert seen == [(len(tr) * data.views, set(range(11)))]               # 33 fitting recordings x 2 views
    assert len(conv.clips) == len(data.clips) and rates.shape == (2048,)
    run.conv_dev(data, tr, 0, tmp_path)
    assert len(seen) == 1 and json.loads((tmp_path / 'conv-train.json').read_text())['loss']  # second call loads


def test_once_computes_once_and_leaves_no_temp(tmp_path):
    calls = []
    first = run.once(tmp_path / 'a.json', lambda: calls.append(1) or np.array([3, 4]))
    second = run.once(tmp_path / 'a.json', lambda: calls.append(1) or np.array([0, 0]))
    assert calls == [1] and first.tolist() == second.tolist() == [3, 4] and not list(tmp_path.glob('*.tmp'))


@pytest.mark.parametrize('kind', run.LIQUIDS)
def test_each_liquid_calibrates_and_predicts(toy, tmp_path, kind):
    data, tr, va = toy
    rates = sum(np.asarray(c.sum(0)).ravel() for c in data.clips) / (np.sum(data.durations_ms) * .001)
    base = ReservoirSpec.from_json(run.ROOT / 'protocol/reservoir.json')
    pred = run.s2(kind, base, 500, data, rates, 1, tr, va, tmp_path, 8, 'float32')
    assert pred.shape == va.shape and pred.min() >= 0 and pred.max() < 11
    g, rate = json.loads((tmp_path / 'calibration.json').read_text())['history'][-1]
    assert 5 <= rate <= 50 and g > 0
