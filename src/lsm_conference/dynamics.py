"""B12 descriptive dynamics (development data only).

pairwise_correlation: mean Pearson r over pairs of active neurons, spike counts in bins of `bin_steps` steps.
reliability: mean row-wise covariance divided by mean variance of two repeats (R = 1 for identical repeats).
jitter_clip: move each input event by round(N(0, sigma_steps)) steps, clipped to the view.
history_difference: v_A - v_B (N,) at the end of [prefix A | suffix] vs [prefix B | suffix] (paired-history memory);
for w_rec = 0 and subthreshold input it equals the homogeneous solution of design Eq. 5 for the prefix difference.
"""
import numpy as np
from scipy.sparse import csr_matrix

from .simulator import simulate


def pairwise_correlation(spikes, bin_steps):
    t = spikes.shape[0] // bin_steps * bin_steps
    if t < 2 * bin_steps:
        return None
    counts = spikes[:t].reshape(-1, bin_steps, spikes.shape[1]).sum(1).astype(float)
    active = counts.std(0) > 0
    if active.sum() < 2:
        return None
    r = np.corrcoef(counts[:, active].T)
    return float(r[np.triu_indices_from(r, 1)].mean())


def reliability(a, b):
    a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True)
    variance_sum = ((a * a) + (b * b)).sum(1)
    valid = variance_sum > 0
    if not valid.any():
        return None
    return float(np.mean(2 * (a[valid] * b[valid]).sum(1) / variance_sum[valid]))


def jitter_clip(clip, sigma_steps, rng):
    c = clip.tocoo(); shift = np.rint(rng.normal(0, sigma_steps, c.nnz)).astype(int)
    rows = np.clip(c.row + shift, 0, clip.shape[0] - 1)
    return csr_matrix((c.data, (rows, c.col)), shape=clip.shape)


def history_difference(prefix_a, prefix_b, suffix, w_rec, model, *, trace=False):
    """Voltage difference (N,) at the final step, or (S + 1, N) from common-suffix onset."""
    drives = np.stack([np.vstack([prefix_a, suffix]), np.vstack([prefix_b, suffix])])
    t = drives.shape[1] * model.step_s
    v = simulate(drives, np.array([t, t]), w_rec, model, precision='float64', trace=True)['v']
    if trace:
        return v[0, len(prefix_a) - 1:] - v[1, len(prefix_a) - 1:]
    return v[0, -1] - v[1, -1]
