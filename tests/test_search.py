import json

import numpy as np
from lsm_conference.evaluate import Evaluation
from lsm_conference.records import Graph
from lsm_conference.reservoir import edge_table
from lsm_conference.search import Ledger, run_class_cma, run_hill, run_patch_arm, run_random


def setup(n=50, seed=0):
    rng = np.random.default_rng(seed); exc = np.arange(n) < 40
    mask = rng.random((n, n)) < .2; np.fill_diagonal(mask, False)
    g = Graph(rng.uniform(0, 1, (n, 8)), mask * rng.uniform(.1, 1, (n, n)) * np.where(exc, 1, -1)[None], exc)
    return g, edge_table(g)


def ev(acc):
    return Evaluation(acc, [acc] * 11, [], 10., 20., 0., None, 'h', .1, .05, 'ok')


def rows(path):
    return [json.loads(l) for l in open(path)]


def test_failed_proposal_consumes_budget(tmp_path):
    g, e = setup(); led = Ledger(tmp_path / 'L.jsonl', 'L', 1)
    calls = []
    def propose(i, cum, hist):
        if i == 1:
            raise RuntimeError('no patch written')
        return {'ops': [{'select': {'edge_ids': [10 ** 9]}, 'mult': 1.2}]} if i % 2 else \
            {'ops': [{'select': {'class_pair': 'EE'}, 'mult': 1.2}]}
    sel = run_patch_arm(propose, True, 5, lambda cum: calls.append(1) or ev(.5), led, e, g.excitatory, .4)
    r = rows(tmp_path / 'L.jsonl')
    assert len(r) == 5 and [x['index'] for x in r] == list(range(5))
    assert [x['status'] for x in r] == ['ok', 'invalid', 'ok', 'invalid', 'ok'] and len(calls) == 3
    assert sel['index'] == 0 and sel['cv_accuracy'] == .5      # ties go to the earlier evaluation


def test_start_point_wins_ties_and_score_failures_are_logged(tmp_path):
    g, e = setup(); led = Ledger(tmp_path / 'R.jsonl', 'R', 1)
    def score(cum):
        raise FloatingPointError('nonfinite')
    sel = run_random(np.random.default_rng(0), 4, score, led, e, g.excitatory, .4)
    assert sel['index'] == -1 and [x['status'] for x in rows(tmp_path / 'R.jsonl')] == ['failed'] * 4


def test_hill_keeps_only_strict_improvements(tmp_path):
    g, e = setup(); led = Ledger(tmp_path / 'H.jsonl', 'H', 1)
    accs = iter([.5, .5, .6, .55, .6])
    sel = run_hill(np.random.default_rng(1), 5, lambda cum: ev(next(accs)), led, e, g.excitatory, .4)
    r = rows(tmp_path / 'H.jsonl')
    assert [x['kept'] for x in r] == [True, False, True, False, False] and sel['index'] == 2


def test_class_cma_ledger_has_exactly_b_rows_and_class_ops(tmp_path):
    g, e = setup(); led = Ledger(tmp_path / 'C.jsonl', 'C', 1)
    sel = run_class_cma(3, 11, lambda cum: ev(float(np.mean(cum))), led, e, g.excitatory, .4)
    r = rows(tmp_path / 'C.jsonl')
    assert len(r) == 11 and all(len(x['patch']['ops']) == 4 for x in r)
    assert all(.5 <= op['mult'] <= 2 for x in r for op in x['patch']['ops'])
    assert sel['cv_accuracy'] == max(x['cv_accuracy'] for x in r)


def test_resume_replays_ledger_without_rescoring(tmp_path):
    g, e = setup(); accs = [.5, .45, .6, .55, .7, .52]
    def propose(i, cum, hist):
        assert len(hist) == i
        return {'ops': [{'select': {'class_pair': 'EE' if i % 2 else 'EI'}, 'mult': 1.05}]} if i != 3 else \
            {'ops': [{'select': {'edge_ids': [10 ** 9]}, 'mult': 1.2}]}
    full = Ledger(tmp_path / 'full.jsonl', 'L', 1)
    seen_full = []
    run_patch_arm(lambda i, c, h: seen_full.append(c.copy()) or propose(i, c, h), True, 6,
                  lambda cum, it=iter(accs): ev(next(it)), full, e, g.excitatory, .4)
    part = Ledger(tmp_path / 'part.jsonl', 'L', 1); it = iter(accs)
    run_patch_arm(propose, True, 4, lambda cum: ev(next(it)), part, e, g.excitatory, .4)
    seen, scored = [], []
    best = run_patch_arm(lambda i, c, h: seen.append((i, c.copy())) or propose(i, c, h), True, 6,
                         lambda cum: scored.append(1) or ev(next(it)),
                         part, e, g.excitatory, .4, done=rows(tmp_path / 'part.jsonl'))
    assert [i for i, _ in seen] == [4, 5] and len(scored) == 2
    assert all(np.array_equal(c, seen_full[i]) for i, c in seen)
    strip = lambda r: {k: v for k, v in r.items() if k not in ('wall_s',)}
    assert [strip(r) for r in rows(tmp_path / 'part.jsonl')] == [strip(r) for r in rows(tmp_path / 'full.jsonl')]
    assert best['index'] == 5 and best['cv_accuracy'] == .7   # i=3 invalid consumes no score
