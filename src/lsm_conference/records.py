"""Event recordings with native clocks and observation durations in seconds."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class EventSample:
    sample_id: str
    group_id: str
    split: str
    ticks: np.ndarray
    channels: np.ndarray
    tick_seconds: float
    origin_tick: int
    duration_s: float
    label: int
    native_times_s: np.ndarray | None = None
    source_audit: dict | None = None

    def __post_init__(self):
        if self.ticks.ndim != 1 or self.channels.shape != self.ticks.shape:
            raise ValueError('event arrays must have matching one-dimensional shape')
        if self.ticks.dtype != np.int64 or self.channels.dtype != np.int64:
            raise ValueError('ticks and channels must be int64')
        if self.split not in {'train', 'validation', 'test'}:
            raise ValueError('invalid split')
        if not self.sample_id or not self.group_id or self.label < 0:
            raise ValueError('invalid sample identity or label')
        if not np.isfinite(self.tick_seconds) or self.tick_seconds <= 0:
            raise ValueError('tick_seconds must be positive')
        if not np.isfinite(self.duration_s) or self.duration_s <= 0:
            raise ValueError('duration_s must be positive')
        if self.native_times_s is not None:
            if self.native_times_s.shape != self.ticks.shape or not np.isfinite(self.native_times_s).all() or np.any(self.native_times_s < 0):
                raise ValueError('invalid native floating timestamps')
        if np.any(self.channels < 0) or np.any(self.ticks < self.origin_tick):
            raise ValueError('negative relative time or channel')
