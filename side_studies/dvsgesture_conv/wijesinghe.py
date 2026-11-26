"""Wijesinghe et al. 2019 single liquid (Front. Neurosci. 13:504), a documented adaptation.

Sources: [W] Tables 1-2; neuron equations and the values [W] leaves out from Diehl & Cook's code (peter-u-diehl/stdp-mnist
d527ca3); see research_notes/kaiser-wijesinghe-source-audit-2026-11-26.md. Units: v mV; ge, gi dimensionless (x nS).
Neuron (conductance LIF, [DC]): tau dv/dt = (v_rest - v) + ge (E_exc - v) + gi (E_inh - v) ; dge/dt = -ge / 1 ms ;
  dgi/dt = -gi / 2 ms. E: tau 100 ms, rest -65, reset -65, threshold -52, E_inh -100 mV, refractory 5 ms.
  I: tau 10 ms, rest -60, reset -45, threshold -40, E_inh -85 mV, refractory 2 ms. E_exc 0 mV. v(0) = rest - 40 mV.
  Spike when v > threshold; v held at reset while refractory. Adaptive theta omitted ([W] has no STDP; theta - offset = 0).
Integration (adaptation): substep delta = 0.5 ms ([DC] dt), two per 1 ms input step. Per substep: arrivals add to
  ge/gi; with ge, gi frozen, v <- v_inf + (v - v_inf) exp(-delta (1 + ge + gi) / tau),
  v_inf = (v_rest + ge E_exc + gi E_inh) / (1 + ge + gi) (exponential Euler; [DC] used Brian 1's Euler);
  threshold, reset; ge, gi decay exactly. A spike reaches its targets at the next substep (no delay is stated).
Topology ([W] Table 1, random masks, E:I 4:1, no self-connections): EE 40 %, EI 40 %, IE 50 %, II 0 % at the native
  1,000-neuron liquid (800 E, 200 I); at N neurons p_XY = p_native * n_X,native / n_X keeps the native in-degree
  (owner decision 2026-11-26). Weights U(0, 1). Input to E only: p = 10 % per channel ([W] image setting, owner
  decision), weight g_in U(0, 1) added to ge. Inputs of 1 ms step k arrive at its first substep.
Neurons are ordered E first. Readout features: window.py (same as the Maass arm), spikes of both substeps per step.
"""
import math
from dataclasses import dataclass
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from window import batched

H, SUB, E_EXC, TAU_GE, TAU_GI = .001, 2, 0., .001, .002
PARAM = {'tau': (.1, .01), 'rest': (-65., -60.), 'reset': (-65., -45.), 'thr': (-52., -40.),
         'e_inh': (-100., -85.), 'ref': (.005, .002)}                  # (E, I)
P_NATIVE, N_NATIVE, P_IN = {'EE': .4, 'EI': .4, 'IE': .5, 'II': 0.}, {'E': 800, 'I': 200}, .1


@dataclass
class Wijesinghe:
    excitatory: np.ndarray  # (N,) bool, E first
    w_e: np.ndarray         # (N post, N_E pre)
    w_i: np.ndarray         # (N post, N_I pre)
    w_in: np.ndarray        # (N, J)


def make_wijesinghe(n, j, seed, g_in):
    ne = 4 * n // 5; count = {'E': ne, 'I': n - ne}; exc = np.arange(n) < ne
    rng = np.random.default_rng(seed)
    w = {'E': np.zeros((n, ne), np.float32), 'I': np.zeros((n, n - ne), np.float32)}
    for key, p in P_NATIVE.items():
        x, y = key                                                      # pre x -> post y
        rows = slice(0, ne) if y == 'E' else slice(ne, n)
        shape = (count[y], count[x])
        w[x][rows] = (rng.random(shape) < p * N_NATIVE[x] / count[x]) * rng.uniform(0, 1, shape)
    np.fill_diagonal(w['E'][:ne], 0.)                                   # E->E block is square; II is empty
    w_in = (rng.random((n, j)) < P_IN) * exc[:, None] * rng.uniform(0, 1, (n, j)) * g_in
    return Wijesinghe(exc, w['E'], w['I'], w_in)


@lru_cache(maxsize=8)
def _executor(ne, ni, trace):
    n, delta = ne + ni, H / SUB
    per = {k: np.concatenate([np.full(ne, e), np.full(ni, i)]) for k, (e, i) in PARAM.items()}
    ref = np.round(per['ref'] / delta).astype(np.int32)
    ge_decay, gi_decay = math.exp(-delta / TAU_GE), math.exp(-delta / TAU_GI)  # Python floats keep float32 carries

    def execute(drives, active, decay, integral, include, widths, w_e, w_i):
        f0 = drives.dtype
        tau, rest, reset, thr, e_inh = (jnp.asarray(per[k], f0) for k in ('tau', 'rest', 'reset', 'thr', 'e_inh'))
        state = (rest - 40., jnp.zeros(n, f0), jnp.zeros(n, f0), jnp.zeros(n, jnp.int32), jnp.zeros(n, bool),
                 jnp.zeros(n, f0), jnp.zeros((len(widths), n), f0), jnp.zeros(n, f0))

        def substep(c, drive, s):
            v, ge, gi, release, fired = c
            spikes = fired.astype(f0)
            ge = ge + drive + w_e @ spikes[:ne]; gi = gi + w_i @ spikes[ne:]
            g = 1 + ge + gi
            v_inf = (rest + ge * E_EXC + gi * e_inh) / g
            eligible = s >= release
            v = jnp.where(eligible, v_inf + (v - v_inf) * jnp.exp(-delta * g / tau), reset)
            fired = eligible & (v > thr)
            v = jnp.where(fired, reset, v); release = jnp.where(fired, s + 1 + ref, release)
            return v, ge * ge_decay, gi * gi_decay, release, fired

        def step(old, x):
            k, drive, act, dec, integ, keep = x
            c, z, area, counts = old[:5], old[5], old[6], old[7]
            c = substep(c, drive, SUB * k); first = c[4]
            c = substep(c, jnp.zeros_like(drive), SUB * k + 1)
            fired = first | c[4]
            area = area + integ[:, None] * z[None, :]
            counted = jnp.where(keep, fired, False).astype(f0)          # refractory >= 2 substeps: at most 1 spike
            new = (*c, dec * z + counted, area, counts + counted)
            new = jax.tree_util.tree_map(lambda a, b: jnp.where(act, a, b), new, old)  # padding steps freeze
            return new, ((new[0], fired & act) if trace else None)

        xs = (jnp.arange(len(drives), dtype=jnp.int32), drives, active, decay, integral, include)
        state, ys = jax.lax.scan(step, state, xs)
        out = ((state[6] / widths[:, None]).reshape(-1), state[7])
        return out + ys if trace else out

    return jax.jit(jax.vmap(execute, in_axes=(0,) * 6 + (None,) * 2))


def simulator(liq, precision='float32', trace=False):
    """-> f(drives (B, T, N), *window.step_terms) returning features (B, W*N), counts (B, N)[, v, fired (B, T, N)].
    v in the trace is the value after the second substep of each step."""
    dt = np.float64 if precision == 'float64' else np.float32
    ne = int(liq.excitatory.sum())
    run_batch = _executor(ne, len(liq.excitatory) - ne, trace)
    w_e, w_i = jnp.asarray(np.asarray(liq.w_e, dt)), jnp.asarray(np.asarray(liq.w_i, dt))
    return lambda drives, *terms: run_batch(drives, *terms, w_e, w_i)


def run(liq, clips, durations_ms, batch, precision, tau_r=.02, windows=4):
    dt = np.float64 if precision == 'float64' else np.float32
    return batched(simulator(liq, precision), clips, durations_ms, liq.w_in, batch, H, tau_r, windows, dt)
