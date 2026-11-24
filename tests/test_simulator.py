import numpy as np
import pytest
from lsm_conference.records import ModelConfig
from lsm_conference.simulator import simulate

H = .001


def cfg(n, tm=.03, ts=.003):
    return ModelConfig(n, tm, ts, 1., 0., .002, .002, H, H, .02, 4)


def run(drives, w_rec, model):
    out = simulate(np.asarray(drives, float)[None], np.array([len(drives) * H]), np.asarray(w_rec, float), model,
                   precision='float64', trace=True)
    return {k: v[0] for k, v in out.items()}


@pytest.mark.parametrize('tm,ts', [(.03, .003), (.02, .02)])
def test_subthreshold_matches_eq6(tm, ts):
    drives = np.zeros((50, 1)); drives[0, 0] = .3
    v = run(drives, np.zeros((1, 1)), cfg(1, tm, ts))['v'][:, 0]
    t = (np.arange(50) + 1) * H
    exact = .3 * (t / tm * np.exp(-t / tm) if tm == ts else ts / (ts - tm) * (np.exp(-t / ts) - np.exp(-t / tm)))
    np.testing.assert_allclose(v, exact, rtol=0, atol=1e-10)


def test_recurrent_sign_and_delay():
    drives = np.zeros((20, 3)); drives[5, 0] = 50.   # neuron 0 (E) fires in step 5, neuron 1 (I) never driven
    w = np.zeros((3, 3)); w[2, 0] = .5; w[2, 1] = -.5
    out = run(drives, w, cfg(3))
    fired, v = out['fired'], out['v']
    assert fired[5, 0] and fired[:9, 0].sum() == 1   # it may fire again after refractory
    # spike at end of step 5 (t = 6 ms) arrives 2 ms later, at the start of step 8 (t = 8 ms)
    assert np.all(v[:8, 2] == 0) and v[8, 2] > 0
    drives2 = np.zeros((20, 3)); drives2[5, 1] = 50.
    v2 = run(drives2, w, cfg(3))['v']
    assert np.all(v2[:8, 2] == 0) and v2[8, 2] < 0


def test_refractory_clamp_two_steps():
    drives = np.full((12, 1), 50.)
    out = run(drives, np.zeros((1, 1)), cfg(1))
    first = int(np.argmax(out['fired'][:, 0]))
    assert np.all(out['v'][first:first + 3, 0] == 0)
    assert not out['fired'][first + 1:first + 3, 0].any() and out['fired'][first + 3, 0]


def test_bit_identical_replay_and_shapes():
    rng = np.random.default_rng(0)
    drives = rng.exponential(.3, size=(2, 100, 20)) * (rng.random((2, 100, 20)) < .1)
    w = rng.normal(0, .2, (20, 20)); np.fill_diagonal(w, 0)
    a = simulate(drives, np.array([.1, .08]), w, cfg(20), precision='float64')
    b = simulate(drives, np.array([.1, .08]), w, cfg(20), precision='float64')
    assert a['features'].shape == (2, 80) and a['counts'].shape == (2, 20)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])


def test_run_clips_matches_direct_batches():
    from scipy.sparse import csr_matrix
    from lsm_conference.records import Graph
    from lsm_conference.simulator import run_clips
    rng = np.random.default_rng(1)
    clips = [csr_matrix((rng.random((60, 8)) < .05).astype(np.float32)) for _ in range(5)]
    w_in = rng.uniform(0, 2, (20, 8)); w = rng.normal(0, .2, (20, 20)); np.fill_diagonal(w, 0)
    w = np.abs(w) * np.where(np.arange(20) < 16, 1, -1)[None]
    g = Graph(w_in, w, np.arange(20) < 16)
    feats, counts = run_clips(clips, [60, 60, 55, 60, 40], g, cfg(20), batch_size=2, precision='float64')
    drives = np.stack([c @ w_in.T for c in clips])
    direct = simulate(drives, np.array([60, 60, 55, 60, 40]) * H, w, cfg(20), precision='float64')
    np.testing.assert_allclose(feats, direct['features'], atol=1e-12)
    np.testing.assert_array_equal(counts, direct['counts'])
