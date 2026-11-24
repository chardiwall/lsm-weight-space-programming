import hashlib
import json
from pathlib import Path

import pytest
from lsm_conference.freeze import choose_budget, projected_gpu_hours

ROOT = Path(__file__).parents[1]


def test_cost_rule():
    assert projected_gpu_hours(50, 5, .1) == pytest.approx(5 * 226 * .1 + 3 + 30)
    assert choose_budget(.02) == (50, 5)
    assert choose_budget(.4) == (20, 5)          # P(30,5) = 334 > 300, P(20,5) = 254 (derived)
    assert choose_budget(1.0) == (12, 3)         # P(12,5) = 430 > 300; with S = 3, P(12,3) = 270 (derived)
    with pytest.raises(RuntimeError):
        choose_budget(10.)


def test_frozen_protocol_if_present():
    f = ROOT / 'protocol/frozen.json'
    if not f.exists():
        pytest.skip('protocol not frozen yet')
    d = json.loads(f.read_text())
    assert d['test_unlocked'] in (False, True)
    assert d['budget'] in (50, 40, 30, 20, 12) and len(d['seeds']) in (3, 5)
    assert d['splits_sha256'] == json.loads((ROOT / 'protocol/splits.json').read_text())['sha256']
    assert d['prompt_sha256'] == hashlib.sha256((ROOT / 'protocol/llm-prompt.md').read_bytes()).hexdigest()
    assert d['reservoir_sha256'] == hashlib.sha256((ROOT / 'protocol/reservoir.json').read_bytes()).hexdigest()
    assert {k: d['llm'][k] for k in ('cli', 'model', 'model_reasoning_effort')} == \
        {'cli': 'codex', 'model': 'gpt-6-astra', 'model_reasoning_effort': 'high'}
    assert d['budget'] == choose_budget(d['t_gpu_hours_per_evaluation'])[0]
