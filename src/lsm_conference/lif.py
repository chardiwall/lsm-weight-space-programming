"""Exact subthreshold flow for exponentially decaying current (design Eq. 6).

Ported unchanged from lsm-search src/lsm_search/lif.py (sha256 e8a7c9ae22fa88d1..., owner's code, no licence file).
v(t+dt) = E_L + beta_m (v - E_L) + c I,  I(t+dt) = beta_s I,  beta = exp(-dt/tau),
c = tau_s/(tau_s - tau_m) (beta_s - beta_m), with the tau_s = tau_m limit c = (dt/tau) exp(-dt/tau).
"""
import math
import numpy as np
from .records import ModelConfig


def decay_coefficients(dt: float, tau_m: float, tau_s: float) -> tuple[float, float, float]:
    if not all(math.isfinite(t) and t > 0 for t in (dt, tau_m, tau_s)):
        raise ValueError('interval and time constants must be positive')
    bm, bs = math.exp(-dt/tau_m), math.exp(-dt/tau_s)
    x = dt * (1/tau_m - 1/tau_s)
    if abs(x) < 1e-4:
        c = bm * dt/tau_m * (math.expm1(x)/x if x else 1.)
    else:
        c = tau_s/(tau_s-tau_m) * (bs-bm)
    return bm, bs, c


def advance(v: np.ndarray, current: np.ndarray, dt: float,
            config: ModelConfig) -> tuple[np.ndarray, np.ndarray]:
    if v.shape != current.shape or not np.isfinite(v).all() or not np.isfinite(current).all():
        raise ValueError('invalid continuous state')
    bm, bs, c = decay_coefficients(dt, config.tau_m_s, config.tau_s_s)
    return config.rest + bm*(v-config.rest) + c*current, bs*current
