"""Shared observation for the Kaiser and Wijesinghe simulators, identical to the Maass arm's features.

Step terms copied from lsm_conference.simulator.simulate (owner's code): per 1 ms step k with true interval dt_k,
  area[w] += integral[k, w] * z      (z before step k's spikes; exact integral of the decaying filter in window w)
  z <- exp(-dt_k / tau_r) z + counted_k,  counted only while the step ends before the duration (half-open)
  feature[w] = area[w] / width_w      window-mean filtered spikes, (W*N,) per clip.
"""
import numpy as np


def step_terms(durations_s, steps, h, tau_r, windows):
    """durations_s (B,) -> active (B, T) bool, decay (B, T), integral (B, T, W), include (B, T) bool, widths (B, W)."""
    durations = np.asarray(durations_s, float)
    start = np.arange(steps) * h
    end = np.minimum(((np.arange(steps) + 1) * h)[None, :], durations[:, None])
    dt = np.maximum(0., end - start[None, :])
    edges = durations[:, None] * np.linspace(0, 1, windows + 1)[None, :]
    lo = np.maximum(start[None, :, None], edges[:, None, :-1]); hi = np.minimum(end[:, :, None], edges[:, None, 1:])
    overlap = np.maximum(hi - lo, 0.)
    integral = tau_r * np.exp(-np.maximum(lo - start[None, :, None], 0.) / tau_r) * (-np.expm1(-overlap / tau_r))
    return dt > 0, np.exp(-dt / tau_r), integral, (end < durations[:, None]) & (dt > 0), np.diff(edges, axis=1)


def batched(simulate, clips, durations_ms, w_in, batch, h, tau_r, windows, dtype):
    """Stream clips [csr (T, J)] through simulate(drives (B, T, N), *step_terms) in fixed-size batches; the last
    batch is padded by repeating its final clip. Returns features (C, W*N) and spike counts (C, N)."""
    feats, counts = [], []
    for lo in range(0, len(clips), batch):
        idx = list(range(lo, min(lo + batch, len(clips)))); real = len(idx)
        idx += [idx[-1]] * (batch - real)
        drives = np.stack([np.asarray(clips[i] @ w_in.T) for i in idx]).astype(dtype)
        terms = step_terms([durations_ms[i] * .001 for i in idx], drives.shape[1], h, tau_r, windows)
        out = simulate(drives, *[t.astype(dtype) if t.dtype != bool else t for t in terms])
        f, c = np.asarray(out[0]), np.asarray(out[1])
        if not np.isfinite(f).all():
            raise FloatingPointError('nonfinite liquid state')
        feats.append(f[:real]); counts.append(c[:real])
    return np.concatenate(feats), np.concatenate(counts)
