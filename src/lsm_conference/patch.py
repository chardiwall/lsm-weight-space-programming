"""Shared patch rules for arms C, R, H and L (B6): edits change only magnitudes of existing recurrent edges.

A patch is JSON {"ops": [{"select": {<one selector>}, "mult": m}, ...], "rationale": "..."} with 1-64 ops applied in
order. Selectors: edge_ids [int] (row index of reservoir.edge_table, (post, pre) row-major), class_pair "XY"
(presynaptic X -> postsynaptic Y, X, Y in {E, I}), post_neurons [int], pre_neurons [int]. m must be finite and > 0,
so signs and the zero pattern never change. The cumulative per-edge multiplier against T is clipped to CLIP
(UNVERIFIED) and each clipped edge is counted. w_in, neuron parameters and the readout are not reachable.
"""
import math

import numpy as np

from .records import Graph

CLIP = (0.5, 2.0)
MAX_OPS = 64
SELECTORS = ('edge_ids', 'class_pair', 'post_neurons', 'pre_neurons')


class PatchError(ValueError):
    pass


def _ints(v, hi, name):
    if not isinstance(v, list) or not v or not all(isinstance(i, int) and not isinstance(i, bool) for i in v):
        raise PatchError(f'{name} must be a nonempty list of integers')
    if min(v) < 0 or max(v) >= hi:
        raise PatchError(f'{name} out of range [0, {hi})')
    return v


def validate_patch(patch, edges, excitatory):
    """Return the patch unchanged if valid; raise PatchError otherwise. edges (E, 2) (post, pre)."""
    if not isinstance(patch, dict) or set(patch) - {'ops', 'rationale'} or not isinstance(patch.get('ops'), list):
        raise PatchError('patch must be {"ops": [...], "rationale": "..."}')
    ops = patch['ops']
    if not 1 <= len(ops) <= MAX_OPS:
        raise PatchError(f'1 to {MAX_OPS} ops required')
    n = len(excitatory)
    for op in ops:
        if not isinstance(op, dict) or set(op) != {'select', 'mult'} or not isinstance(op['select'], dict):
            raise PatchError('each op is {"select": {...}, "mult": m}')
        m = op['mult']
        if isinstance(m, bool) or not isinstance(m, (int, float)) or not math.isfinite(m) or m <= 0:
            raise PatchError('mult must be a finite positive number')
        if len(op['select']) != 1 or next(iter(op['select'])) not in SELECTORS:
            raise PatchError(f'exactly one selector from {SELECTORS}')
        (k, v), = op['select'].items()
        if k == 'class_pair':
            if v not in ('EE', 'EI', 'IE', 'II'):
                raise PatchError('class_pair must be EE, EI, IE or II')
        else:
            _ints(v, len(edges) if k == 'edge_ids' else n, k)
    return patch


def _selected(sel, edges, excitatory):
    (k, v), = sel.items()
    if k == 'edge_ids':
        return np.asarray(v)
    if k == 'post_neurons':
        return np.flatnonzero(np.isin(edges[:, 0], v))
    if k == 'pre_neurons':
        return np.flatnonzero(np.isin(edges[:, 1], v))
    pre = excitatory[edges[:, 1]] == (v[0] == 'E'); post = excitatory[edges[:, 0]] == (v[1] == 'E')
    return np.flatnonzero(pre & post)


def apply_patch(cum, patch, edges, excitatory):
    """cum (E,) per-edge multipliers against T -> (new cum (E,), number of edges clipped)."""
    raw = np.array(cum, np.float64)
    for op in patch['ops']:
        raw[_selected(op['select'], edges, excitatory)] *= op['mult']
    new = np.clip(raw, *CLIP)
    return new, int(np.sum(new != raw))


def patched_graph(t_graph, edges, cum):
    w = t_graph.w_rec.copy(); w[edges[:, 0], edges[:, 1]] *= cum
    return Graph(t_graph.w_in, w, t_graph.excitatory)


def random_patch(rng, edges, excitatory):
    """One op: selector type uniform; 5 % of neurons or 1 % of edges; mult log-uniform in CLIP."""
    kind = SELECTORS[rng.integers(len(SELECTORS))]; n = len(excitatory)
    if kind == 'edge_ids':
        v = sorted(rng.choice(len(edges), max(1, round(.01 * len(edges))), replace=False).tolist())
    elif kind == 'class_pair':
        v = ('EE', 'EI', 'IE', 'II')[rng.integers(4)]
    else:
        v = sorted(rng.choice(n, max(1, round(.05 * n)), replace=False).tolist())
    m = float(np.exp(rng.uniform(np.log(CLIP[0]), np.log(CLIP[1]))))
    return {'ops': [{'select': {kind: v}, 'mult': m}], 'rationale': 'random'}
