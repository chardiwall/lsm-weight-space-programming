import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
from run_arm_c import flatten, held, main, prompt  # noqa: E402
from test_program import program  # noqa: E402

HINTS = ('increase', 'decrease', 'stronger', 'weaker', 'should', 'example', 'e.g.', 'try ')


@pytest.mark.parametrize('arm,turn', [('S', 0), ('M', 0), ('W', 0), ('S', 1), ('M', 3)])
def test_prompt_renders_without_hints(arm, turn):
    text = prompt(arm, turn, 5, .25, 3600)
    assert f'turn {turn} of a run with turns 0 to 5' in text and '{' not in text.replace('{"', '').replace('{{', '')
    assert all(h not in text.lower() for h in HINTS)
    assert ('Design the whole network' in text) == (arm == 'S' and turn == 0)
    assert ('targeted rewrite' in text) == (turn > 0)


def test_flatten_and_held():
    before = {'a': {'b': [1.0, 2.0]}, 'c': 0.5}
    after = {'a': {'b': [1.0, 2.3]}, 'c': 0.45}
    assert flatten(before) == {'a.b.0': 1.0, 'a.b.1': 2.0, 'c': .5}
    up = {'metric': 'a.b.1', 'direction': 'up', 'min_change': .1}
    assert held(up, before, after, {}) is True
    assert held(up, before, after, {'a.b.1': .5}) is False
    assert held(dict(up, direction='down'), before, after, {}) is False
    assert held({'metric': 'c', 'direction': 'down', 'min_change': 0}, before, after, {}) is True
    assert held(dict(up, metric='missing'), before, after, {}) is None


def fake_data(tmp_path):
    root = tmp_path / 'train'; paths = []
    rng = np.random.default_rng(0)
    for s in (1, 2):
        for c in range(11):
            d = root / f'user{s:02d}_lab'; d.mkdir(parents=True, exist_ok=True)
            t = np.sort(rng.uniform(0, 300, 200)); t[0] = 0
            raw = np.column_stack([rng.integers(0, 128, 200), rng.integers(0, 128, 200), rng.integers(0, 2, 200), t])
            np.save(d / f'{c}.npy', raw.astype(float)); paths.append(f'user{s:02d}_lab/{c}.npy')
    pilot = tmp_path / 'pilot.json'; pilot.write_text(json.dumps({'recordings': paths}))
    return root, pilot


def turn(tmp_path, root, pilot, arm, k, src, starts=None):
    work = tmp_path / f'work-{arm}-{k}'
    common = ['--arm', arm, '--turn', str(k), '--run', str(tmp_path / 'run'), '--work', str(work)]
    main(['prepare', *common, '--budget', '2'] + (['--starts', str(starts)] if starts else []))
    if src is not None:
        (work / 'program.py').write_text(src)
    main(['evaluate', *common, '--train-root', str(root), '--pilot', str(pilot)])
    return work


def ledger(tmp_path, arm):
    return [json.loads(x) for x in (tmp_path / 'run' / arm / 'ledger.jsonl').read_text().splitlines()]


def test_loop_keeps_only_strict_improvements_and_charges_invalid(tmp_path):
    root, pilot = fake_data(tmp_path)
    turn(tmp_path, root, pilot, 'S', 0, program())
    work = turn(tmp_path, root, pilot, 'S', 1, program())
    assert (work / 'incumbent/program.py').exists() and (work / 'incumbent/graph.npz').exists()
    assert (work / 'ledger.jsonl').read_text().count('\n') == 1
    turn(tmp_path, root, pilot, 'S', 2, None)
    rows = ledger(tmp_path, 'S')
    assert [r['status'] for r in rows] == ['ok', 'ok', 'invalid'] and [r['kept'] for r in rows] == [True, False, False]
    assert rows[1]['predicted_effect_held'] is False and 'missing' in rows[2]['error']
    assert len(rows[0]['data_card_sha256']) == 64 and 'activity_health' in json.loads(
        (tmp_path / 'run/S/incumbent/diagnostics.json').read_text())


def test_start_turn_may_change_only_the_readout(tmp_path):
    root, pilot = fake_data(tmp_path)
    starts = tmp_path / 'starts'; starts.mkdir(); (starts / 'maass.py').write_text(program())
    work = turn(tmp_path, root, pilot, 'M', 0, program().replace('np.zeros(11)}', 'np.ones(11)}'), starts)
    assert (work / 'start/program.py').read_text() == program()
    turn(tmp_path, root, pilot, 'M', 0, program().replace('* 0.5', '* 0.25'), starts)
    rows = ledger(tmp_path, 'M')
    assert [r['status'] for r in rows] == ['ok', 'invalid'] and 'start network' in rows[1]['error']


def test_noise_floor_from_second_seed(tmp_path):
    root, pilot = fake_data(tmp_path)
    starts = tmp_path / 'starts'; starts.mkdir(); (starts / 'maass.py').write_text(program())
    turn(tmp_path, root, pilot, 'M', 0, program(), starts)
    main(['noise', '--run', str(tmp_path / 'run'), '--train-root', str(root), '--pilot', str(pilot)])
    floor = json.loads((tmp_path / 'run/noise.json').read_text())
    assert floor['performance.accuracy'] == 0 and 'structure.recurrent_blocks_pre->post.E->E.sum' in floor
    assert floor['structure.recurrent_blocks_pre->post.E->E.sum'] > 0
    assert [r['kind'] for r in ledger(tmp_path, 'M')] == ['turn', 'noise']


def test_seed_reaches_prompt_build_and_ledger(tmp_path):
    root, pilot = fake_data(tmp_path)
    work = tmp_path / 'w'
    common = ['--arm', 'S', '--turn', '0', '--run', str(tmp_path / 'run'), '--work', str(work), '--seed', '3']
    main(['prepare', *common]); (work / 'program.py').write_text(program())
    main(['evaluate', *common, '--train-root', str(root), '--pilot', str(pilot)])
    assert 'build(3)' in (work / 'prompt.md').read_text() and ledger(tmp_path, 'S')[0]['seed'] == 3


def test_noise_floor_from_s_turn_zero(tmp_path):
    root, pilot = fake_data(tmp_path)
    turn(tmp_path, root, pilot, 'S', 0, program())
    main(['noise', '--arm', 'S', '--run', str(tmp_path / 'run'), '--train-root', str(root), '--pilot', str(pilot)])
    assert (tmp_path / 'run/noise.json').exists() and ledger(tmp_path, 'S')[-1]['seed'] == 2


def test_confirm_scores_incumbent_once_and_stays_hidden(tmp_path):
    root, pilot = fake_data(tmp_path)
    confirm = tmp_path / 'confirm.json'
    confirm.write_text(json.dumps({'recordings': json.loads(pilot.read_text())['recordings'][11:]}))
    turn(tmp_path, root, pilot, 'S', 0, program())
    turn(tmp_path, root, pilot, 'S', 1, program().replace('* 0.5', '* 0.25'))
    args = ['confirm', '--arm', 'S', '--run', str(tmp_path / 'run'), '--train-root', str(root), '--pilot', str(confirm)]
    main(args)
    row = ledger(tmp_path, 'S')[-1]
    inc = json.loads((tmp_path / 'run/S/incumbent/result.json').read_text())
    assert row['kind'] == 'confirm' and row['turn'] == inc['turn'] and row['program_sha256'] == inc['program_sha256']
    assert row['status'] == 'ok' and (tmp_path / 'run/S/confirm/diagnostics.json').exists()
    with pytest.raises(SystemExit, match='already'):
        main(args)
    work = turn(tmp_path, root, pilot, 'S', 2, program())
    assert 'confirm' not in (work / 'ledger.jsonl').read_text() and not (work / 'confirm').exists()
