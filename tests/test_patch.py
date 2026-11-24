import json

import numpy as np
import pytest
from lsm_conference.patch import CLIP, PatchError, apply_patch, patched_graph, random_patch, validate_patch
from lsm_conference.records import Graph
from lsm_conference.reservoir import edge_table


def graph(n=30, seed=0):
    rng = np.random.default_rng(seed); exc = np.arange(n) < 24
    mask = rng.random((n, n)) < .2; np.fill_diagonal(mask, False)
    w = mask * rng.uniform(.1, 1, (n, n)) * np.where(exc, 1, -1)[None]
    return Graph(rng.uniform(0, 1, (n, 8)), w, exc)


def test_patch_preserves_everything_else():
    g = graph(); e = edge_table(g); cum = np.ones(len(e))
    p = {'ops': [{'select': {'class_pair': 'EI'}, 'mult': 1.7}, {'select': {'post_neurons': [0, 3]}, 'mult': .6},
                 {'select': {'edge_ids': [0, 5, 9]}, 'mult': 1.9}], 'rationale': 'x'}
    cum, _ = apply_patch(cum, validate_patch(p, e, g.excitatory), e, g.excitatory)
    h = patched_graph(g, e, cum)
    np.testing.assert_array_equal(h.w_in, g.w_in)
    np.testing.assert_array_equal(h.w_rec != 0, g.w_rec != 0)
    np.testing.assert_array_equal(np.sign(h.w_rec), np.sign(g.w_rec))
    assert not np.array_equal(h.w_rec, g.w_rec)


def test_class_pair_touches_only_that_class():
    g = graph(); e = edge_table(g)
    cum, _ = apply_patch(np.ones(len(e)), validate_patch({'ops': [{'select': {'class_pair': 'IE'}, 'mult': 1.5}]}, e, g.excitatory),
                         e, g.excitatory)
    pre_i = ~g.excitatory[e[:, 1]]; post_e = g.excitatory[e[:, 0]]
    assert np.all(cum[pre_i & post_e] == 1.5) and np.all(cum[~(pre_i & post_e)] == 1)


def test_cumulative_multiplier_clipped():
    g = graph(); e = edge_table(g); p = validate_patch({'ops': [{'select': {'edge_ids': [1]}, 'mult': 2.}] * 3}, e, g.excitatory)
    cum, clipped = apply_patch(np.ones(len(e)), p, e, g.excitatory)
    assert cum[1] == CLIP[1] and clipped == 1
    cum, _ = apply_patch(cum, validate_patch({'ops': [{'select': {'edge_ids': [1]}, 'mult': .1 ** 0 * .5}] * 4}, e, g.excitatory),
                         e, g.excitatory)
    assert cum[1] == CLIP[0]


@pytest.mark.parametrize('bad', [
    {'ops': []}, {'ops': [{'select': {'edge_ids': [10 ** 6]}, 'mult': 1.1}]},
    {'ops': [{'select': {'class_pair': 'EX'}, 'mult': 1.1}]}, {'ops': [{'select': {'edge_ids': [0]}, 'mult': -1}]},
    {'ops': [{'select': {'edge_ids': [0]}, 'mult': float('nan')}]}, {'ops': [{'select': {'w_in': 1}, 'mult': 1.1}]},
    {'ops': [{'select': {'edge_ids': [0], 'class_pair': 'EE'}, 'mult': 1.1}]}, {'ops': [{'select': {'edge_ids': [0]}, 'mult': 1.1}] * 65},
    {'ops': [{'select': {'edge_ids': [0]}, 'mult': 1.1, 'tau_m': 3}]}, 'not a dict', {'ops': [{'select': {'post_neurons': [999]}, 'mult': 1.1}]}])
def test_invalid_patches_rejected(bad):
    g = graph(); e = edge_table(g)
    with pytest.raises(PatchError):
        validate_patch(bad, e, g.excitatory)


def test_random_patch_is_valid_json():
    g = graph(); e = edge_table(g); rng = np.random.default_rng(0)
    for _ in range(50):
        p = json.loads(json.dumps(random_patch(rng, e, g.excitatory)))
        validate_patch(p, e, g.excitatory)
        assert .5 <= p['ops'][0]['mult'] <= 2
