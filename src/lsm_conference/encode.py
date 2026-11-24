"""DVS Gesture recording -> per-view sparse input clips (fixed observation, pilot settings UNVERIFIED).

Ported unchanged in behaviour from lsm-search scripts/run_gesture_accuracy.py `encode`
(sha256 c751f10584e0854d...) with `integer_values` from src/lsm_search/datasets.py (sha256 9f44ffaee4f9ed61...);
owner's code, no licence file. raw (events, 4) = x, y, p, t_ms; t is converted ms -> us as installed Tonic does.
Channels: sensor pixels pooled by `factor`, channel = 2 (y w + x) + OFF (lsm_conference.events.visual_channel), so
ON and OFF are separate nonnegative channels. An event at t us arrives at step ceil(t / 1 ms) of its view.
"""
import numpy as np
from scipy.sparse import csr_matrix

from .events import visual_channel


def _integers(values, name):
    a = np.asarray(values)
    if a.dtype.kind not in 'iuf' or not np.isfinite(a).all() or np.any(a != np.floor(a)) or np.any(a < 0):
        raise ValueError(f'{name} must contain finite nonnegative integer values')
    return a.astype(np.int64)


def encode(raw, factor, windows, clip_ms, views):
    """Returns frames (windows*C,) full-recording counts, clips [views x csr (clip_ms, C)], durations ms, audit."""
    if (np.ndim(raw) != 2 or raw.shape[1] != 4 or not len(raw) or factor <= 0
            or 128 % factor or min(windows, clip_ms, views) < 1):
        raise ValueError('nonempty x/y/p/t matrix and divisor of 128 required')
    x, y, p = [_integers(raw[:, i], 'source field') for i in range(3)]
    native = np.array(raw[:, 3], copy=True)
    if (not np.isfinite(native).all() or np.any(native < 0) or np.any(native[1:] < native[:-1])
            or np.any(native > np.iinfo(np.int64).max / 1000)):
        raise ValueError('invalid source timestamps')
    native *= 1000
    ticks = native.astype(np.int64)
    if np.any(x >= 128) or np.any(y >= 128) or np.any(p > 1) or np.any(np.diff(ticks) < 0):
        raise ValueError('invalid sensor/polarity/timestamp domain')
    ticks = ticks - ticks[0]; duration = int(ticks[-1]) + 1000; width = 128 // factor
    channels = visual_channel(x // factor, y // factor, p == 1, width); count = 2 * width * width
    bins = np.minimum(windows - 1, ticks * windows // duration)
    frames = np.bincount(bins * count + channels, minlength=windows * count).astype(np.float32)
    last = max(0, duration // 1000 - clip_ms)
    starts = [last // 2] if views == 1 else np.linspace(0, last, views).astype(int)
    clips, durations, source_counts, late_counts = [], [], [], []
    for start in starts:
        keep = (ticks >= start * 1000) & (ticks < (start + clip_ms) * 1000)
        arrivals = (ticks[keep] - start * 1000 + 999) // 1000
        end = min(clip_ms, duration / 1000 - start); delivered = arrivals < end
        clips.append(csr_matrix((np.ones(delivered.sum(), np.float32),
                                 (arrivals[delivered], channels[keep][delivered])), shape=(clip_ms, count)))
        durations.append(end); source_counts.append(int(keep.sum())); late_counts.append(int((~delivered).sum()))
    return frames, clips, durations, dict(source_in_views=source_counts, quantization_late_in_views=late_counts)
