"""Event recordings with native clocks and observation durations in seconds.

ModelConfig and Graph ported unchanged from lsm-search src/lsm_search/records.py
(sha256 70f0737868c6e0b0..., owner's code, no licence file).
"""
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


@dataclass(frozen=True)
class ModelConfig:
    n: int
    tau_m_s: float
    tau_s_s: float
    threshold: float
    rest: float
    delay_s: float
    refractory_s: float
    step_s: float
    input_quantum_s: float
    filter_tau_s: float
    windows: int

    def __post_init__(self):
        for name in ('tau_m_s', 'tau_s_s', 'delay_s', 'refractory_s',
                     'step_s', 'input_quantum_s', 'filter_tau_s'):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')
        if not np.isfinite([self.threshold, self.rest]).all() or self.threshold <= self.rest:
            raise ValueError('threshold must exceed finite rest')
        if not isinstance(self.n, int) or self.n < 1 or not isinstance(self.windows, int) or self.windows < 1:
            raise ValueError('n and windows must be positive integers')
        for name in ('delay_s', 'refractory_s', 'input_quantum_s'):
            ratio = getattr(self, name) / self.step_s
            if not np.isclose(ratio, round(ratio), rtol=0, atol=1e-10):
                raise ValueError(f'{name} must align with integration grid')


@dataclass(frozen=True)
class Graph:
    w_in: np.ndarray
    w_rec: np.ndarray
    excitatory: np.ndarray

    def __post_init__(self):
        n = self.w_rec.shape[0]
        if self.w_rec.shape != (n, n) or self.w_in.ndim != 2 or self.w_in.shape[0] != n:
            raise ValueError('incompatible target-first weight shapes')
        if self.excitatory.shape != (n,) or self.excitatory.dtype != bool:
            raise ValueError('invalid neuron types')
        if not np.isfinite(self.w_rec).all() or not np.isfinite(self.w_in).all():
            raise ValueError('nonfinite weights')
        if np.any(np.diag(self.w_rec)) or np.any(self.w_in < 0):
            raise ValueError('self connection or negative input weight')
        signs = np.where(self.excitatory, 1, -1)
        if np.any(self.w_rec * signs[None, :] < 0):
            raise ValueError('presynaptic sign violation')
