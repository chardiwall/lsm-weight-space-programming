"""Maass-style 500-neuron reservoir generator (B1 reconstruction; values in protocol/reservoir.json).

P_ij = C_xy exp(-(D_ij / lambda)^2) for presynaptic class x of j and postsynaptic class y of i (Maass et al. 2002,
Appendix B), no self-connections. |w_ij| = a0 r_xy Uniform(0, 2), a0 = 1 / K_EE (expected E->E in-degree of an
E neuron), sign = presynaptic type. W_in = mask(p_in) g_in a_j(alpha) Uniform(0, 2) (design Eq. 8).
Weights are voltage-equivalent jumps; threshold 1 = 15 mV of the source. Shapes: w_rec (N post, N pre), w_in (N, J).
`input_scaling` ported unchanged from lsm-search src/lsm_search/graph.py (sha256 5acf502ad8be2ff6..., owner's code).
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .records import Graph, ModelConfig


@dataclass(frozen=True)
class ReservoirSpec:
    n: int
    grid: tuple
    n_excitatory: int
    position_seed: int
    lam: float
    C: dict
    r: dict
    tau_m_s: float
    tau_s_s: float
    threshold: float
    rest: float
    refractory_s: float
    delay_s: float
    step_s: float
    input_quantum_s: float
    p_in: float
    alpha: float
    g_in: float | None

    @classmethod
    def from_json(cls, path):
        d = json.loads(Path(path).read_text())
        if d['reset'] != d['rest']:
            raise ValueError('hard reset to rest is the only supported reset')
        names = cls.__dataclass_fields__.keys()
        return cls(**{k: d[k] for k in names if k not in ('lam', 'grid')}, lam=d['lambda'], grid=tuple(d['grid']))

    def model(self, filter_tau_s=.02, windows=4) -> ModelConfig:
        return ModelConfig(self.n, self.tau_m_s, self.tau_s_s, self.threshold, self.rest, self.delay_s,
                           self.refractory_s, self.step_s, self.input_quantum_s, filter_tau_s, windows)


def input_scaling(rates: np.ndarray, alpha: float) -> np.ndarray:
    if rates.ndim != 1 or not np.isfinite(rates).all() or np.any(rates < 0) or not 0 <= alpha <= 1:
        raise ValueError('invalid rates or alpha')
    active = rates > 0
    if not active.any():
        raise ValueError('all training channels inactive')
    ref = np.median(rates[active])
    result = np.zeros_like(rates, dtype=float)
    result[active] = np.clip((ref/(.01*ref + rates[active]))**alpha, .1, 10.)
    return result


def positions_and_types(spec):
    """Integer grid points (N, 3) in row-major order; fixed-seed choice of the inhibitory neurons."""
    axes = [np.arange(k) for k in spec.grid]
    pos = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3).astype(float)
    if len(pos) != spec.n:
        raise ValueError('grid does not hold n neurons')
    exc = np.ones(spec.n, bool)
    exc[np.random.default_rng(spec.position_seed).permutation(spec.n)[:spec.n - spec.n_excitatory]] = False
    return pos, exc


def _pair(table, exc):
    """(post, pre) matrix of a class-pair table keyed 'XY' = presynaptic X -> postsynaptic Y."""
    pre = np.where(exc, 'E', 'I')
    return np.array([[table[x + y] for x in pre] for y in pre])


def make_reservoir(spec, rates, seed) -> Graph:
    if spec.g_in is None:
        raise ValueError('g_in must be calibrated before building the input map')
    pos, exc = positions_and_types(spec)
    rng = np.random.default_rng(seed)
    d2 = ((pos[:, None] - pos[None]) ** 2).sum(-1)
    p = _pair(spec.C, exc) * np.exp(-d2 / spec.lam ** 2)
    np.fill_diagonal(p, 0.)
    k_ee = p[np.ix_(exc, exc)].sum(1).mean()                     # expected E->E in-degree (derived)
    mask = rng.random((spec.n, spec.n)) < p
    w_rec = mask * _pair(spec.r, exc) / k_ee * rng.uniform(0, 2, (spec.n, spec.n))
    w_rec *= np.where(exc, 1., -1.)[None, :]
    j = len(rates)
    w_in = (rng.random((spec.n, j)) < spec.p_in) * rng.uniform(0, 2, (spec.n, j))
    w_in *= spec.g_in * input_scaling(np.asarray(rates, float), spec.alpha)[None, :]
    return Graph(w_in, w_rec, exc)


def edge_table(graph) -> np.ndarray:
    """(E, 2) int array of (post, pre) for every existing recurrent edge, row-major; row index = edge ID."""
    return np.argwhere(graph.w_rec != 0)
