"""Kaiser et al. 2017 liquid (Bioinspir. Biomim. 12:055001, Tables 1-3), a documented adaptation.

Sources and gaps: research_notes/kaiser-wijesinghe-source-audit-2026-11-26.md. Owner decisions 2026-11-26: Maass 2002
lambda-law topology and Maass App. B U/D/F fill what [K] leaves unstated; native in-degrees at any N.
Units: v in mV; currents stored as R*I in mV with R = tau_m / C_m = 30 ms / 30 pF = 1 GOhm, so 1 pA -> 1 mV; h = 1 ms.
Neuron (NEST iaf_psc_exp, [K] Table 2): tau_m dv/dt = -(v - E_L) + I_ex + I_in + I_b ; dI_x/dt = -I_x / tau_x,
  E_L 0, V_th 15, V_reset 13.8, v(0) 10 mV; tau_m 30, tau_ex 3, tau_in 2, t_ref 2 ms. Exact flow per step
  (lsm_conference.lif.decay_coefficients): v <- E_L + bm (v - E_L) + c_ex I_ex + c_in I_in + (1 - bm) I_b ;
  I_x <- bs_x I_x ; v held at V_reset while refractory.
Recurrent ([K] Table 3): weight Normal(mu, 0.7|mu|) pA, mu 5 (EE), 25 (EI), -20 (IE, II), 'XY' = pre X -> post Y;
  the sign of each drawn weight picks the current port (NEST rule). Delay normal_clipped(10, 20) ms in [3, 200],
  rounded to whole steps. Clipped draws are redrawn (Inferred from NEST's normal_clipped vs _to_boundary naming).
Dynamic synapses (Markram et al. 1998 Eqs. 3-4, before-spike reading, see the audit note): for spike n of pre j after
  gap Delta: u_n = U + u_{n-1} (1 - U) e^{-Delta/F} ; R_n = R_{n-1} (1 - u_{n-1}) e^{-Delta/D} + 1 - e^{-Delta/D} ;
  amplitude w u_n R_n ; first spike u = U, R = 1. U, D (s), F (s): Maass 2002 means, SD 50 %; draws outside
  (0, 1] for U or <= 0 for D, F are replaced from Uniform(0, 2 mean) (Inferred: 'an appropriate uniform distribution').
Input ([K] Table 1, 102,400 synapses over 1,000 E neurons): each E neuron takes each of the J channels with
  p = 102.4 / J; static weight g_in * lognormal_clipped(2.65, 0.025) in [0, 14.9] pA, parameters of the underlying
  normal (Inferred). Bias I_b ~ Normal(1.0, 0.7) pA per neuron, constant (Inferred from Table 3 'noise' and 'current bias').
Event ordering per step k (as lsm_conference.simulator): arrivals at the step start, integrate, threshold, reset;
  a spike in step k reaches its target at step k + 1 + d. Readout features: window.py (same as the Maass arm).
"""
from dataclasses import dataclass
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from lsm_conference.lif import decay_coefficients
from lsm_conference.reservoir import _pair, positions_and_types
from window import batched

H, E_L, V_TH, V_RESET, V_0 = .001, 0., 15., 13.8, 10.
TAU_M, TAU_EX, TAU_IN, T_REF = .03, .003, .002, .002
W_MEAN = {'EE': 5., 'EI': 25., 'IE': -20., 'II': -20.}
UDF = {'EE': (.5, 1.1, .05), 'EI': (.05, .125, 1.2), 'IE': (.25, .7, .02), 'II': (.32, .144, .06)}
DELAY_MS, IN_PER_E, IN_LOGN, IN_MAX, BIAS = (10., 20., 3., 200.), 102.4, (2.65, .025), 14.9, (1., .7)


@dataclass
class Kaiser:
    excitatory: np.ndarray  # (N,) bool
    pre: np.ndarray         # (E,) edge arrays
    post: np.ndarray
    delay: np.ndarray       # (E,) steps
    w: np.ndarray           # (E,) pA, signed
    U: np.ndarray
    D: np.ndarray           # s
    F: np.ndarray           # s
    w_in: np.ndarray        # (N, J) pA
    bias: np.ndarray        # (N,) pA


def _redrawn(rng, draw, lo, hi, size):
    x = draw(size)
    while (bad := (x < lo) | (x > hi)).any():
        x[bad] = draw(int(bad.sum()))
    return x


def _positive(rng, mean, size, upper=np.inf):
    x = rng.normal(mean, .5 * mean, size)
    bad = (x <= 0) | (x > upper)
    x[bad] = rng.uniform(0, 2 * mean, int(bad.sum()))
    return x


def make_kaiser(spec, j, seed, g_in):
    """spec: lsm_conference ReservoirSpec carrying n, grid, n_excitatory, position_seed, lam, C; j input channels."""
    pos, exc = positions_and_types(spec)
    rng = np.random.default_rng(seed)
    p = _pair(spec.C, exc) * np.exp(-((pos[:, None] - pos[None]) ** 2).sum(-1) / spec.lam ** 2)
    np.fill_diagonal(p, 0.)
    post, pre = np.nonzero(rng.random(p.shape) < p)
    w, U, D, F = (np.empty(len(pre)) for _ in range(4))
    for key, mu in W_MEAN.items():
        m = (exc[pre] == (key[0] == 'E')) & (exc[post] == (key[1] == 'E')); k = int(m.sum())
        w[m] = rng.normal(mu, .7 * abs(mu), k)
        u, d, f = UDF[key]
        U[m], D[m], F[m] = _positive(rng, u, k, 1.), _positive(rng, d, k), _positive(rng, f, k)
    mu, sd, lo, hi = DELAY_MS
    delay = np.round(_redrawn(rng, lambda s: rng.normal(mu, sd, s), lo, hi, len(pre))).astype(np.int32)
    gain = _redrawn(rng, lambda s: np.exp(rng.normal(*IN_LOGN, s)), 0., IN_MAX, (spec.n, j))
    w_in = (rng.random((spec.n, j)) < IN_PER_E / j) * exc[:, None] * gain * g_in
    return Kaiser(exc, pre.astype(np.int32), post.astype(np.int32), delay, w, U, D, F, w_in,
                  rng.normal(*BIAS, spec.n))


def tm_step(u, R, U, D, F, gap):
    """(u_{n-1}, R_{n-1}) and the inter-spike gap (s; inf before the first spike) -> (u_n, R_n)."""
    recover = jnp.exp(-gap / D)
    return U + u * (1 - U) * jnp.exp(-gap / F), R * (1 - u) * recover + 1 - recover


@lru_cache(maxsize=8)
def _executor(n, slots, trace):
    bm, bse, ce = decay_coefficients(H, TAU_M, TAU_EX)
    _, bsi, ci = decay_coefficients(H, TAU_M, TAU_IN)
    ref = round(T_REF / H)

    def execute(drives, active, decay, integral, include, widths, pre, post, delay, w, U, D, F, bias):
        # drives (T, N); active, decay, include (T,); integral (T, W); widths (W,); edge arrays (E,); bias (N,)
        f0, e = drives.dtype, len(pre)
        state = (jnp.full(n, V_0, f0), jnp.zeros(n, f0), jnp.zeros(n, f0), jnp.zeros(n, jnp.int32),
                 jnp.zeros((slots, n), f0), jnp.zeros((slots, n), f0), U, jnp.ones(e, f0),
                 jnp.full(n, -jnp.inf, f0), jnp.zeros(n, f0), jnp.zeros((len(widths), n), f0), jnp.zeros(n, f0))

        def step(old, x):
            v, iex, iin, release, qex, qin, u, R, last, z, area, counts = old
            k, drive, act, dec, integ, keep = x
            s = k % slots
            iex = iex + drive + qex[s]; iin = iin + qin[s]
            qex, qin = qex.at[s].set(0), qin.at[s].set(0)
            eligible = k >= release
            v = jnp.where(eligible, E_L + bm * (v - E_L) + ce * iex + ci * iin + (1 - bm) * bias, V_RESET)
            iex, iin = bse * iex, bsi * iin
            fired = eligible & (v >= V_TH)
            v = jnp.where(fired, V_RESET, v); release = jnp.where(fired, k + 1 + ref, release)
            t, hit = (k + 1) * H, fired[pre]
            u_n, R_n = tm_step(u, R, U, D, F, t - last[pre])
            u, R = jnp.where(hit, u_n, u), jnp.where(hit, R_n, R)
            amp = jnp.where(hit, w * u * R, 0.)
            arrive = (k + 1 + delay) % slots
            qex = qex.at[arrive, post].add(jnp.maximum(amp, 0.)); qin = qin.at[arrive, post].add(jnp.minimum(amp, 0.))
            last = jnp.where(fired, t, last)
            area = area + integ[:, None] * z[None, :]
            counted = jnp.where(keep, fired, False).astype(f0)
            new = (v, iex, iin, release, qex, qin, u, R, last, dec * z + counted, area, counts + counted)
            new = jax.tree_util.tree_map(lambda a, b: jnp.where(act, a, b), new, old)  # padding steps freeze
            return new, ((new[0], fired & act) if trace else None)

        xs = (jnp.arange(len(drives), dtype=jnp.int32), drives, active, decay, integral, include)
        state, ys = jax.lax.scan(step, state, xs)
        out = ((state[10] / widths[:, None]).reshape(-1), state[11])
        return out + ys if trace else out

    return jax.jit(jax.vmap(execute, in_axes=(0,) * 6 + (None,) * 8))


def simulator(liq, precision='float32', trace=False):
    """-> f(drives (B, T, N), *window.step_terms) returning features (B, W*N), counts (B, N)[, v, fired (B, T, N)]."""
    dt = np.float64 if precision == 'float64' else np.float32
    args = [jnp.asarray(a) for a in (liq.pre, liq.post, liq.delay)] + \
           [jnp.asarray(np.asarray(a, dt)) for a in (liq.w, liq.U, liq.D, liq.F, liq.bias)]
    run_batch = _executor(len(liq.excitatory), int(liq.delay.max(initial=0)) + 2, trace)
    return lambda drives, *terms: run_batch(drives, *terms, *args)


def run(liq, clips, durations_ms, batch, precision, tau_r=.02, windows=4):
    dt = np.float64 if precision == 'float64' else np.float32
    return batched(simulator(liq, precision), clips, durations_ms, liq.w_in, batch, H, tau_r, windows, dt)
