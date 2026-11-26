"""Kaiser and Wijesinghe liquids: hand-computed flows, delays, signs, the Markram recursion and builder in-degrees."""
import math
from dataclasses import replace

import numpy as np
import pytest

import run  # noqa: F401  (puts conference-paper/src on sys.path)
from kaiser import Kaiser, make_kaiser, tm_step
from kaiser import simulator as k_sim
from lsm_conference.features import pool_spikes
from lsm_conference.lif import decay_coefficients
from lsm_conference.reservoir import ReservoirSpec
from wijesinghe import Wijesinghe, make_wijesinghe
from wijesinghe import simulator as w_sim
from window import step_terms


def one_clip(sim, drives, duration_s=None):
    """drives (T, N) for one clip -> (features (W*N,), counts (N,), v (T, N), fired (T, N))."""
    t = len(drives)
    terms = step_terms([duration_s or t * .001], t, .001, .02, 4)
    out = sim(drives[None].astype(np.float64), *[a.astype(np.float64) if a.dtype != bool else a for a in terms])
    return tuple(np.asarray(a)[0] for a in out)


def trace(sim, drives):
    return one_clip(sim, drives)[2:]


def kaiser(n, edges=(), bias=0.):
    pre, post, w, d = (np.array([e[i] for e in edges]) for i in range(4))
    e = len(edges)
    return Kaiser(np.ones(n, bool), pre.astype(np.int32), post.astype(np.int32), d.astype(np.int32), w.astype(float),
                  np.ones(e), np.full(e, 1e-6), np.full(e, 1e-6), np.zeros((n, 1)), np.full(n, bias))


def test_kaiser_single_neuron_matches_exact_flow():
    bm, bs, c = decay_coefficients(.001, .03, .003)
    drives = np.zeros((6, 1)); drives[0] = 5.                          # 5 pA -> 5 mV-equivalent at R = 1 GOhm
    v, fired = trace(k_sim(kaiser(1), 'float64', True), drives)
    want, i = [], 5.
    x = 10.
    for _ in range(6):
        x = bm * x + c * i; i *= bs; want.append(x)
    assert np.allclose(v[:, 0], want, atol=1e-12) and fired.sum() == 0


def test_kaiser_bias_relaxes_to_bias_voltage():
    v, _ = trace(k_sim(kaiser(1, bias=3.), 'float64', True), np.zeros((400, 1)))
    assert abs(v[-1, 0] - 3.) < 1e-3                                   # tau_m dv/dt = -(v - 0) + R I_b


@pytest.mark.parametrize('w', [50., -50.])
def test_kaiser_delay_and_sign_port(w):
    bm = decay_coefficients(.001, .03, .003)[0]
    drives = np.zeros((10, 2)); drives[0, 0] = 300.                     # neuron 0 fires in step 0
    v, fired = trace(k_sim(kaiser(2, [(0, 1, w, 5)]), 'float64', True), drives)
    assert fired[0, 0] and not fired[1:3, 0].any()                      # 2 ms refractory
    free = 10. * bm ** np.arange(1, 11)
    assert np.allclose(v[:6, 1], free[:6])                              # nothing arrives before step 0 + 1 + 5
    assert (v[6, 1] > free[6]) == (w > 0)                               # positive -> I_ex, negative -> I_in


def test_markram_recursion():
    u, R = tm_step(.3, .2, .5, 1.1, .05, np.inf)                        # first spike: state ignored
    assert np.allclose([u, R], [.5, 1.])
    u2, R2 = tm_step(u, R, .5, 1.1, .05, .01)
    assert np.isclose(u2, .5 + .5 * .5 * math.exp(-.2))                 # Eq. 3
    assert np.isclose(R2, .5 * math.exp(-.01 / 1.1) + 1 - math.exp(-.01 / 1.1))
    assert R2 < 1                                                       # depression after a spike


def test_kaiser_builder():
    spec = replace(ReservoirSpec.from_json(run.ROOT / 'protocol/reservoir.json'), n=500, grid=(10, 10, 5),
                   n_excitatory=400)
    liq = make_kaiser(spec, 2048, seed=0, g_in=1.)
    e = liq.excitatory
    assert abs((liq.w_in[e] > 0).sum(1).mean() - 102.4) < 2 and not liq.w_in[~e].any()
    assert liq.w_in.max() <= 14.9 and liq.delay.min() >= 3 and liq.delay.max() <= 200
    assert (liq.U > 0).all() and (liq.U <= 1).all() and (liq.D > 0).all() and (liq.F > 0).all()
    assert liq.w[e[liq.pre] & e[liq.post]].mean() > 0 > liq.w[~e[liq.pre]].mean()


def wij(ne, ni, w_i=None, w_e=None):
    n = ne + ni
    return Wijesinghe(np.arange(n) < ne, np.zeros((n, ne)) if w_e is None else w_e,
                      np.zeros((n, ni)) if w_i is None else w_i, np.zeros((n, 1)))


def test_wijesinghe_relaxation_from_initial_voltage():
    v, fired = trace(w_sim(wij(1, 1), 'float64', True), np.zeros((3, 2)))
    assert np.allclose(v[0], [-65 - 40 * math.exp(-.001 / .1), -60 - 40 * math.exp(-.001 / .01)])
    assert fired.sum() == 0


def test_wijesinghe_signs():
    base, _ = trace(w_sim(wij(1, 1), 'float64', True), np.zeros((3, 2)))
    up = np.zeros((3, 2)); up[0, 0] = .05                               # small excitatory conductance into E
    assert trace(w_sim(wij(1, 1), 'float64', True), up)[0][0, 0] > base[0, 0]
    # Inhibition pulls v towards E_inh = -100 mV: up while v < -100 (v(0) = -105), down once v > -100 (t > 13.4 ms).
    base, _ = trace(w_sim(wij(1, 1), 'float64', True), np.zeros((30, 2)))
    for k, lower in ((0, False), (20, True)):
        kick = np.zeros((30, 2)); kick[k, 1] = 50.                      # I fires in step k's first substep
        v, fired = trace(w_sim(wij(1, 1, w_i=np.array([[5.], [0.]])), 'float64', True), kick)
        assert fired[k, 1] and (v[k, 0] < base[k, 0]) == lower


def test_wijesinghe_builder_keeps_native_in_degree():
    liq = make_wijesinghe(2000, 2048, seed=0, g_in=1.)
    e = liq.excitatory
    assert abs((liq.w_e[e] > 0).sum(1).mean() - 320) < 5               # 40 % of 800 native E
    assert abs((liq.w_i[e] > 0).sum(1).mean() - 100) < 3               # 50 % of 200 native I
    assert not liq.w_i[~e].any() and not np.diag(liq.w_e[e]).any()
    assert abs((liq.w_in[e] > 0).sum(1).mean() - 204.8) < 3 and not liq.w_in[~e].any()


@pytest.mark.parametrize('kind', ['K', 'W'])
def test_features_match_exact_filter_integral(kind):
    """Simulator features = lsm_conference.features.pool_spikes (exact integrator, independent code) on the traced
    spikes: a spike in step k enters the filter at (k + 1) h if that is before the duration; the 37.4 ms duration
    makes the last step partial and the window edges fall inside steps."""
    rng, t, dur = np.random.default_rng(1), 45, .0374
    if kind == 'K':
        sim, drives = k_sim(kaiser(4, [(0, 1, 30., 3), (1, 2, -30., 4), (2, 3, 30., 3)]), 'float64', True), \
            rng.uniform(0, 40, (t, 4))
    else:
        w_e = np.zeros((6, 4)); w_e[1, 0] = w_e[4, 2] = .5
        sim, drives = w_sim(wij(4, 2, w_i=np.full((6, 2), .2), w_e=w_e), 'float64', True), rng.uniform(0, 20., (t, 6))
    features, counts, _, fired = one_clip(sim, drives, dur)
    times = (np.arange(t) + 1) * .001; keep = times < dur
    assert fired[keep].sum() > 5 and not fired[~(np.arange(t) * .001 < dur)].any()   # padding steps are silent
    np.testing.assert_allclose(features, pool_spikes(times[keep], fired[keep].astype(float), dur, .02, 4), atol=1e-12)
    np.testing.assert_array_equal(counts, fired[keep].sum(0))
