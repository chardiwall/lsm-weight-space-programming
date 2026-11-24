"""Search arms over the shared patch space (B6/B7): C class-gain CMA-ES, R random, H hill-climb, L (via propose).

Every arm starts from T (cumulative multipliers = 1, index -1, accuracy start_acc) and spends exactly B evaluations;
an invalid or failed proposal still consumes one. The pick is the best CV accuracy, ties to the earlier evaluation
(T wins ties). Every evaluation appends one JSON line to the ledger (fsync'd), including invalid and failed ones.
"""
import json
import os
import time
import traceback

import numpy as np

from .patch import CLIP, PatchError, apply_patch, random_patch, validate_patch

PAIRS = ('EE', 'EI', 'IE', 'II')


class Ledger:
    def __init__(self, path, arm, seed):
        self.path, self.arm, self.seed = path, arm, seed

    def append(self, **row):
        with open(self.path, 'a') as f:
            f.write(json.dumps({'arm': self.arm, 'seed': self.seed, **row}, default=float) + '\n')
            f.flush(); os.fsync(f.fileno())


def _evaluate(index, patch, base, score, ledger, edges, exc, kept_rule):
    """One budgeted evaluation. Returns (cum, accuracy) or (None, None) when invalid/failed."""
    t = time.perf_counter(); row = dict(index=index, patch=patch)
    try:
        validate_patch(patch, edges, exc)
        cum, clipped = apply_patch(base, patch, edges, exc)
        ev = score(cum)
    except PatchError as e:
        ledger.append(**row, status='invalid', reason=str(e), cv_accuracy=None, kept=False, wall_s=time.perf_counter() - t)
        return None, None
    except Exception as e:  # simulation or readout failure still costs the evaluation
        ledger.append(**row, status='failed', reason=repr(e), traceback=traceback.format_exc(limit=3),
                      cv_accuracy=None, kept=False, wall_s=time.perf_counter() - t)
        return None, None
    kept = kept_rule(ev.cv_accuracy)
    ledger.append(**row, status=ev.status, clipped=clipped, weight_sha256=ev.weight_sha256, cv_accuracy=ev.cv_accuracy,
                  per_class_recall=ev.per_class_recall, rate_e_hz=ev.rate_e_hz, rate_i_hz=ev.rate_i_hz,
                  silent_fraction=ev.silent_fraction, scatter_ratio=ev.scatter_ratio, kept=kept,
                  wall_s=time.perf_counter() - t, gpu_s=ev.sim_s)
    return cum, ev.cv_accuracy


def run_patch_arm(propose, keep_if_better, budget, score, ledger, edges, exc, start_acc, done=()):
    """propose(index, incumbent_cum, history) -> patch. keep_if_better: patch the incumbent (H, L), else T (R).
    done: ledger rows of an interrupted run; they are replayed (patch re-applied, accuracy read back, nothing rescored)
    and the run continues at len(done). Only sound when propose is stateless across turns (L), not for rng arms."""
    ones = np.ones(len(edges)); incumbent, inc_acc = ones, start_acc
    best = {'index': -1, 'cv_accuracy': start_acc, 'cum': ones}; history = []
    for i in range(budget):
        base = incumbent if keep_if_better else ones
        if i < len(done):
            r = done[i]; assert r['index'] == i, (r['index'], i)
            patch, acc = r['patch'], r['cv_accuracy']
            cum = apply_patch(base, patch, edges, exc)[0] if acc is not None else None
            history.append((patch, acc))
        else:
            try:
                patch = propose(i, incumbent, history)
            except Exception as e:
                ledger.append(index=i, patch=None, status='invalid', reason=f'no proposal: {e!r}', cv_accuracy=None, kept=False)
                history.append((None, None)); continue
            cum, acc = _evaluate(i, patch, base, score, ledger, edges, exc, lambda a: a > inc_acc)
            history.append((patch, acc))
        if acc is None:
            continue
        if keep_if_better and acc > inc_acc:
            incumbent, inc_acc = cum, acc
        if acc > best['cv_accuracy']:
            best = {'index': i, 'cv_accuracy': acc, 'cum': cum}
    return best


def run_random(rng, budget, score, ledger, edges, exc, start_acc):
    return run_patch_arm(lambda i, c, h: random_patch(rng, edges, exc), False, budget, score, ledger, edges, exc, start_acc)


def run_hill(rng, budget, score, ledger, edges, exc, start_acc):
    return run_patch_arm(lambda i, c, h: random_patch(rng, edges, exc), True, budget, score, ledger, edges, exc, start_acc)


def run_class_cma(seed, budget, score, ledger, edges, exc, start_acc, sigma0=0.3):
    """CMA-ES (pycma defaults) on 4 log2 class-pair multipliers in [-1, 1], applied to T."""
    import cma
    es = cma.CMAEvolutionStrategy(np.zeros(4), sigma0, {'bounds': [-1, 1], 'seed': seed, 'verbose': -9})
    ones = np.ones(len(edges)); best = {'index': -1, 'cv_accuracy': start_acc, 'cum': ones}; used = 0
    while used < budget:
        xs, fits = es.ask(), []
        for x in xs:
            if used == budget:
                break
            patch = {'ops': [{'select': {'class_pair': p}, 'mult': float(np.clip(2.0 ** v, *CLIP))} for p, v in zip(PAIRS, x)],
                     'rationale': 'cma log2 ' + ' '.join(f'{v:.4f}' for v in x)}
            cum, acc = _evaluate(used, patch, ones, score, ledger, edges, exc, lambda a: a > best['cv_accuracy'])
            fits.append(-acc if acc is not None else 1.0)  # failures get the worst possible fitness
            if acc is not None and acc > best['cv_accuracy']:
                best = {'index': used, 'cv_accuracy': acc, 'cum': cum}
            used += 1
        if len(fits) == len(xs):
            es.tell(xs, fits)
    return best
