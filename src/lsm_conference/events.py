"""Count-preserving event transformations; no labels enter these operations."""
from fractions import Fraction
import numpy as np
from .records import EventSample


def tick_offsets(ticks:np.ndarray,origin:int)->np.ndarray:
    if not np.issubdtype(ticks.dtype,np.integer):raise ValueError('integer source ticks required')
    if not len(ticks):return np.array([],dtype=np.int64)
    limits=np.iinfo(np.int64)
    lo=int(ticks.min())-origin;hi=int(ticks.max())-origin
    if lo<limits.min or hi>limits.max:return ticks.astype(object)-origin
    return ticks.astype(np.int64)-origin


def relative_times(sample: EventSample) -> np.ndarray:
    if sample.native_times_s is not None:
        return sample.native_times_s.copy()
    offsets=tick_offsets(sample.ticks,sample.origin_tick)
    scale = Fraction(str(sample.tick_seconds))
    return np.asarray(np.asarray(offsets, dtype=np.longdouble) * scale.numerator / scale.denominator, dtype=np.float64)


def visual_channel(x: np.ndarray, y: np.ndarray, on: np.ndarray, width: int) -> np.ndarray:
    if width < 1 or x.shape != y.shape or x.shape != on.shape:
        raise ValueError('invalid visual shape or width')
    if np.any(x < 0) or np.any(x >= width) or np.any(y < 0):
        raise ValueError('visual coordinates outside sensor')
    if on.dtype != bool:
        raise ValueError('polarity must be mapped explicitly to boolean ON')
    return (2 * (y * width + x) + ~on).astype(np.int64)


def quantize(sample: EventSample, quantum_s: float) -> tuple[np.ndarray, np.ndarray, int]:
    if not np.isfinite(quantum_s) or quantum_s <= 0:
        raise ValueError('quantum must be positive')
    native = relative_times(sample)
    if np.any(native >= sample.duration_s):
        raise ValueError('source event outside half-open observation window')
    ratio = Fraction(str(quantum_s)) / Fraction(str(sample.tick_seconds))
    # Integer arithmetic prevents a floating rounding error from advancing an event.
    a, b = ratio.numerator, ratio.denominator
    offsets = sample.ticks.astype(object) - sample.origin_tick
    if sample.native_times_s is None:
        bins = np.array([(int(t) * b + a - 1) // a for t in offsets], dtype=np.float64)
    else:
        quantum = Fraction(float(quantum_s))
        ratios = [Fraction(float(t))/quantum for t in native]
        bins = np.array([(r.numerator+r.denominator-1)//r.denominator for r in ratios], dtype=np.float64)
    quantum = Fraction(str(quantum_s))
    times = np.asarray(bins.astype(np.longdouble) * quantum.numerator / quantum.denominator, dtype=np.float64)
    if sample.native_times_s is not None:
        times = bins * quantum_s
    order = np.argsort(times, kind='stable')
    return times[order], sample.channels[order].copy(), int(np.count_nonzero(times >= sample.duration_s))


def arrival_counts(times: np.ndarray, channels: np.ndarray, time_s: float, n_channels: int) -> np.ndarray:
    if times.shape != channels.shape or n_channels < 1:
        raise ValueError('invalid arrival shapes')
    if np.any(channels < 0) or np.any(channels >= n_channels):
        raise ValueError('input channel outside schema')
    return np.bincount(channels[times == time_s], minlength=n_channels)


def quantization_audit(samples,quantum_s:float)->dict:
    total=sum(len(s.ticks) for s in samples)
    late=sum(quantize(s,quantum_s)[2] for s in samples)
    return dict(quantum_s=quantum_s,input_events=total,late_events=late,delivered_events=total-late,
                scope='unique supplied samples; does not count repeated fold simulations')
