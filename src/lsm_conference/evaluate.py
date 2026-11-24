"""Shared evaluator for every arm (B4): one reservoir -> subject-grouped CV accuracy and activity statistics.

Fixed observation (pilot settings, UNVERIFIED): V views per recording, each a csr (T, J) clip; features are
window means of exponentially filtered spikes (tau_r = model.filter_tau_s, model.windows windows) per view, (W*N,).
Readout per outer fold: z-score and normalised ridge (lsm_conference.ridge) fitted on the fitting subjects' views
only, lambda from inner 4-fold subject-grouped CV; a recording's prediction is argmax of its view-summed scores.
"""
import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .geometry import scatter_ratio
from .probes import subject_folds
from .ridge import fit_ridge_path, fit_scaler
from .simulator import run_clips

INNER_FOLDS, INNER_SEED = 4, 20261124


@dataclass
class DevData:
    clips: list          # R*V csr (T, J), recording-major
    durations_ms: list   # R*V
    labels: np.ndarray   # (R,)
    subjects: np.ndarray  # (R,)
    views: int


@dataclass
class Evaluation:
    cv_accuracy: float
    per_class_recall: list
    predictions: list
    rate_e_hz: float
    rate_i_hz: float
    silent_fraction: float
    scatter_ratio: float | None
    weight_sha256: str
    wall_s: float
    sim_s: float
    status: str
    extra: dict = field(default_factory=dict)


def weight_sha256(graph, model):
    h = hashlib.sha256()
    for a in (graph.w_in, graph.w_rec):
        h.update(np.ascontiguousarray(a, np.float64).tobytes())
    h.update(repr(sorted(vars(model).items())).encode())
    return h.hexdigest()


def _scores(x, w, b):
    """x (R, V, D) -> view-summed class scores (R, K)."""
    return np.einsum('rvd,dk->rk', x, w) + x.shape[1] * b


def fit_readout(x, y, groups, fit, lambdas):
    """x (R, V, D), y (R,), fit = recording indices. Returns (mu, scale, w, b, lam); held rows are never read."""
    xf = x[fit]; mu, sd = fit_scaler(xf.reshape(-1, x.shape[2])); z = (xf - mu) / sd
    yv = np.repeat(y[fit], x.shape[1])
    correct = np.zeros(len(lambdas))
    for tr, va in subject_folds(y[fit], groups[fit], INNER_FOLDS, INNER_SEED):
        path = fit_ridge_path(z[tr].reshape(-1, x.shape[2]), np.repeat(y[fit][tr], x.shape[1]), lambdas, 11)
        correct += [np.sum(_scores(z[va], w, b).argmax(1) == y[fit][va]) for w, b in path]
    lam = lambdas[int(np.argmax(correct))]  # first maximum = smallest lambda among ties
    w, b = fit_ridge_path(z.reshape(-1, x.shape[2]), yv, [lam], 11)[0]
    return mu, sd, w, b, np.float64(lam)


def readout_cv(x, y, groups, folds, lambdas):
    pred = np.full(len(y), -1)
    for tr, va in folds:
        mu, sd, w, b, _ = fit_readout(x, y, groups, tr, lambdas)
        pred[va] = _scores((x[va] - mu) / sd, w, b).argmax(1)
    return pred


def evaluate(graph, model, data, folds, lambdas, precision='float32', batch_size=64, cache_dir=None):
    started = time.perf_counter(); key = weight_sha256(graph, model)
    cache = Path(cache_dir) / f'{key}.npz' if cache_dir else None
    if cache is not None and cache.exists():
        z = np.load(cache); feats, counts, sim_s = z['features'], z['counts'], float(z['sim_s'])
    else:
        t = time.perf_counter()
        feats, counts = run_clips(data.clips, data.durations_ms, graph, model, batch_size, precision)
        sim_s = time.perf_counter() - t
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, features=feats, counts=counts, sim_s=sim_s)
    seconds = np.sum(data.durations_ms) * .001
    total = counts.sum(0)                                     # (N,) spikes over all views
    x = feats.reshape(len(data.labels), data.views, -1).astype(np.float64)
    pred = readout_cv(x, data.labels, data.subjects, folds, lambdas)
    held = np.concatenate([va for _, va in folds])
    ok = pred[held] == data.labels[held]
    recall = [float(np.mean(ok[data.labels[held] == c])) for c in range(11)]
    return Evaluation(cv_accuracy=float(ok.mean()), per_class_recall=recall, predictions=pred.tolist(),
                      rate_e_hz=float(total[graph.excitatory].mean() / seconds),
                      rate_i_hz=float(total[~graph.excitatory].mean() / seconds) if (~graph.excitatory).any() else 0.,
                      silent_fraction=float(np.mean(total == 0)),
                      scatter_ratio=scatter_ratio(x.mean(1), data.labels), weight_sha256=key,
                      wall_s=time.perf_counter() - started, sim_s=sim_s,
                      status='silent' if total.sum() == 0 else 'ok')
