import hashlib
from pathlib import Path

import numpy as np
from dataclasses import replace
from lsm_conference.reservoir import ReservoirSpec, edge_table, make_reservoir, positions_and_types

SPEC = ReservoirSpec.from_json(Path(__file__).parents[1] / 'protocol/reservoir.json')
RATES = np.random.default_rng(0).uniform(0, 20, 2048)


def spec():
    return replace(SPEC, g_in=1.0)


def sha(g):
    return hashlib.sha256(np.ascontiguousarray(g.w_rec, np.float64).tobytes()).hexdigest()


def test_seed_determines_weights():
    assert sha(make_reservoir(spec(), RATES, 1)) == sha(make_reservoir(spec(), RATES, 1))
    assert sha(make_reservoir(spec(), RATES, 1)) != sha(make_reservoir(spec(), RATES, 2))


def test_signs_and_diagonal():
    g = make_reservoir(spec(), RATES, 3)
    assert g.excitatory.sum() == 400
    assert np.all(g.w_rec[:, ~g.excitatory] <= 0) and np.all(g.w_rec[:, g.excitatory] >= 0)
    assert not np.any(np.diag(g.w_rec))
    assert g.w_in.shape == (500, 2048) and np.all(g.w_in >= 0)


def test_class_pair_probability_matches_analytic():
    pos, exc = positions_and_types(SPEC)
    d2 = ((pos[:, None] - pos[None]) ** 2).sum(-1)
    g = make_reservoir(spec(), RATES, 4)
    for pre_e, post_e, key in ((1, 1, 'EE'), (1, 0, 'EI'), (0, 1, 'IE'), (0, 0, 'II')):
        block = np.ix_(exc == post_e, exc == pre_e)      # (post, pre)
        p = SPEC.C[key] * np.exp(-d2[block] / SPEC.lam ** 2)
        if pre_e == post_e:
            p = p.copy(); np.fill_diagonal(p, 0)
        count = np.count_nonzero(g.w_rec[block])
        assert abs(count - p.sum()) < 3 * np.sqrt(np.sum(p * (1 - p))), key


def test_ee_mean_weight_is_inverse_in_degree():
    g = make_reservoir(spec(), RATES, 5); e = g.excitatory
    ee = g.w_rec[np.ix_(e, e)]
    k_ee = np.count_nonzero(ee) / e.sum()
    assert abs(np.mean(ee[ee > 0]) * k_ee - 1) < 0.1


def test_edge_table_row_major():
    g = make_reservoir(spec(), RATES, 6); t = edge_table(g)
    assert t.shape == (np.count_nonzero(g.w_rec), 2)
    assert np.all(g.w_rec[t[:, 0], t[:, 1]] != 0)
    assert np.all(np.diff(t[:, 0] * 500 + t[:, 1]) > 0)
