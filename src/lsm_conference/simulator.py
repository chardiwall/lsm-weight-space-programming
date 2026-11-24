"""Batched current-based LIF reservoir on JAX (design Eqs. 5-6), dt = model.step_s.

Ported from lsm-search src/lsm_search/backends/brainpy.py `_compiled` (sha256 422d73d87bd8d076...) and
scripts/run_gesture_accuracy.py `batch_features` (sha256 c751f10584e0854d...), owner's code, no licence file.
Adaptation: BrainPy was used there only for `bm.jit`; this port calls jax.jit directly (same lax.scan recurrence),
and adds an optional per-step trace for tests and dynamics probes.

Per step k (interval dt_k = min((k+1)h, T) - kh):
  I <- I + drive_k + queue[k]                       input and delayed recurrent jumps arrive at the step start
  v <- E_L + beta_m (v - E_L) + c I ; I <- beta_s I  exact flow (Eq. 6); v clamped to E_L while refractory
  fired = eligible & v >= V_th ; v <- E_L ; release = k + 1 + ref_steps
  queue[k + 1 + d] += W_rec @ fired                  a spike at the end of step k arrives d steps later
  feature area += integral_k * z ; z <- e^{-dt/tau_r} z + fired     filtered spikes averaged over W windows
Event ordering: arrivals before integration; recurrence only through the positive delay d.
"""
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from .lif import decay_coefficients

jax.config.update('jax_enable_x64', True)  # float64 for verification; float32 must be requested
# Full-precision matmuls: the GPU default may round float32 operands to TF32, which flips threshold crossings.
jax.config.update('jax_default_matmul_precision', 'highest')


@lru_cache(maxsize=16)
def _executor(n, d, ref, windows, precision, trace):
    dtype = jnp.float64 if precision == 'float64' else jnp.float32

    def execute(drives, dt, beta_m, beta_s, coupling, filter_decay, integrals, include, w_rec, threshold, rest, widths):
        # drives (T, N); dt, beta_m, beta_s, coupling, filter_decay, include (T,); integrals (T, W); widths (W,)
        state = (jnp.full(n, rest, dtype), jnp.zeros(n, dtype), jnp.zeros(n, jnp.int32), jnp.zeros((d + 1, n), dtype),
                 jnp.zeros(n, dtype), jnp.zeros((windows, n), dtype), jnp.zeros(n, dtype), jnp.array(True))

        def step(state, x):
            v, current, release, queue, z, area, counts, valid = state
            k, drive, bm, bs, c, decay, integral, keep, active = x
            current = current + drive + queue[k % (d + 1)]
            queue = queue.at[k % (d + 1)].set(0)
            eligible = k >= release
            v = jnp.where(eligible, rest + bm * (v - rest) + c * current, rest)
            current = bs * current
            fired = eligible & (v >= threshold)
            v = jnp.where(fired, rest, v); release = jnp.where(fired, k + 1 + ref, release)
            queue = queue.at[(k + 1 + d) % (d + 1)].add(w_rec @ fired.astype(dtype))
            area = area + integral[:, None] * z[None, :]
            counted = jnp.where(keep, fired, False).astype(dtype)
            z = decay * z + counted; counts = counts + counted
            valid = valid & jnp.isfinite(v).all() & jnp.isfinite(current).all() & jnp.isfinite(queue).all()
            new = (v, current, release, queue, z, area, counts, valid)
            # zero-duration padding steps freeze every state, including the recurrent queue
            new = jax.tree_util.tree_map(lambda a, b: jnp.where(active, a, b), new, state)
            return new, ((new[0], fired & active) if trace else None)

        xs = (jnp.arange(len(drives), dtype=jnp.int32), drives, beta_m, beta_s, coupling, filter_decay, integrals,
              include, dt > 0)
        state, ys = jax.lax.scan(step, state, xs)
        out = {'features': (state[5] / widths[:, None]).reshape(-1), 'counts': state[6], 'valid': state[7]}
        if trace:
            out['v'], out['fired'] = ys
        return out

    batched = jax.vmap(execute, in_axes=(0, 0, 0, 0, 0, 0, 0, 0, None, None, None, 0))
    return jax.jit(batched)


def simulate(drives, durations_s, w_rec, model, precision='float32', trace=False):
    """drives (B, T, N) voltage-equivalent input jumps per step; durations_s (B,) true observation lengths.

    Returns numpy dict: features (B, W*N) window-mean filtered spikes, counts (B, N) spikes inside the duration,
    and with trace=True also v (B, T, N) end-of-step voltage and fired (B, T, N).
    """
    drives = np.asarray(drives); b, steps, n = drives.shape; h = model.step_s
    start = np.arange(steps) * h
    end = np.minimum(((np.arange(steps) + 1) * h)[None, :], np.asarray(durations_s, float)[:, None])
    dt = np.maximum(0., end - start[None, :])
    coef = np.array([[decay_coefficients(float(t), model.tau_m_s, model.tau_s_s) if t > 0 else (1., 1., 0.)
                      for t in row] for row in dt])
    edges = np.asarray(durations_s, float)[:, None] * np.linspace(0, 1, model.windows + 1)[None, :]
    lo = np.maximum(start[None, :, None], edges[:, None, :-1]); hi = np.minimum(end[:, :, None], edges[:, None, 1:])
    overlap = np.maximum(hi - lo, 0.)
    integral = model.filter_tau_s * np.exp(-np.maximum(lo - start[None, :, None], 0.) / model.filter_tau_s) \
        * (-np.expm1(-overlap / model.filter_tau_s))
    dtype = np.float64 if precision == 'float64' else np.float32
    inputs = [drives, dt, coef[..., 0], coef[..., 1], coef[..., 2], np.exp(-dt / model.filter_tau_s), integral,
              (end < np.asarray(durations_s)[:, None]) & (dt > 0), w_rec, np.asarray(model.threshold),
              np.asarray(model.rest), np.diff(edges, axis=1)]
    arrays = [jnp.asarray(a) if np.asarray(a).dtype == bool else jnp.asarray(np.asarray(a, dtype)) for a in inputs]
    run = _executor(n, round(model.delay_s / h), round(model.refractory_s / h), model.windows, precision, trace)
    out = {k: np.asarray(v) for k, v in run(*arrays).items()}
    if not out.pop('valid').all() or not np.isfinite(out['features']).all():
        raise FloatingPointError('nonfinite reservoir state')
    return out


def run_clips(clips, durations_ms, graph, model, batch_size=64, precision='float32'):
    """Stream clips [csr (T, J)] through simulate in fixed-size batches; the last batch is padded by repeating
    its final clip (padding rows discarded), so one compiled shape serves every batch.
    Returns features (C, W*N) and spike counts (C, N)."""
    feats, counts = [], []
    for lo in range(0, len(clips), batch_size):
        idx = list(range(lo, min(lo + batch_size, len(clips)))); real = len(idx)
        idx += [idx[-1]] * (batch_size - real)
        drives = np.stack([np.asarray(clips[i] @ graph.w_in.T) for i in idx])
        out = simulate(drives, np.array([durations_ms[i] * .001 for i in idx]), graph.w_rec, model, precision)
        feats.append(out['features'][:real]); counts.append(out['counts'][:real])
    return np.concatenate(feats), np.concatenate(counts)
