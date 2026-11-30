import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix

ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'side_studies/dvsgesture_conv')]
from lsm_conference.program import network, simulate  # noqa: E402
from lsm_conference.reservoir import ReservoirSpec, input_scaling, make_reservoir  # noqa: E402
from lsm_conference.simulator import run_clips  # noqa: E402
from make_starts import fill, phase_b_order  # noqa: E402
import wijesinghe  # noqa: E402

RATES = np.random.default_rng(5).uniform(.5, 20, 2048)
SPEC = replace(ReservoirSpec.from_json(ROOT / 'protocol/reservoir.json'), g_in=.6)


def clips_b(views=2, steps=2000, per_ms=60):
    rng = np.random.default_rng(9)
    return [csr_matrix((np.ones(per_ms * steps, np.float32), (rng.integers(0, steps, per_ms * steps),
                        rng.integers(0, 2048, per_ms * steps))), shape=(steps, 2048)) for _ in range(views)]


def to_card(clip):
    c = np.arange(2048)
    return clip[:, 2 * (c % 1024) + 1 - c // 1024].tocsr()


def maass():
    return fill((ROOT / 'starts/maass.py').read_text(), SPEC.g_in, input_scaling(RATES, SPEC.alpha))


def test_fill_requires_every_constant():
    with pytest.raises(ValueError):
        fill((ROOT / 'starts/maass.py').read_text(), 1.)


def test_maass_start_rebuilds_phase_b_reservoir_exactly():
    net = network(maass(), 1); ref = make_reservoir(SPEC, RATES, 1)
    assert np.array_equal(net['w_rec'], ref.w_rec) and np.array_equal(phase_b_order(net['w_in']), ref.w_in)
    assert np.array_equal(net['excitatory'], ref.excitatory)


def test_maass_start_matches_phase_b_simulator():
    src = maass(); net = network(src, 1); clips = clips_b()
    mine = simulate(src, 1, net, [to_card(c) for c in clips])
    feats, counts = run_clips(clips, [2000., 2000.], make_reservoir(SPEC, RATES, 1), SPEC.model(), 2, 'float64')
    assert counts.sum() > 1000
    assert np.abs(mine['features'] - feats).max() <= 1e-5 and np.array_equal(mine['counts'], counts)


def test_wijesinghe_start_matches_side_study():
    src = fill((ROOT / 'starts/wijesinghe.py').read_text(), .3); net = network(src, 1); clips = clips_b()
    mine = simulate(src, 1, net, [to_card(c) for c in clips])
    feats, counts = wijesinghe.run(wijesinghe.make_wijesinghe(500, 2048, 1, .3), clips, [2000., 2000.], 2, 'float64')
    assert counts.sum() > 1000 and net['w_rec'][:, 400:].max() <= 0
    assert np.abs(mine['features'] - feats).max() <= 1e-5 and np.array_equal(mine['counts'], counts)
