"""A2: compression or readout limit? Post hoc probes on the pilot's search-train rows (682 recordings, 15 subjects).

Inputs (staged by slurm/stage.sh under flat names; hashes checked against the pilot evaluation records):
  A0  a0-input-frames.npz = results/dvsgesture-wsp-25081ca8fc85c105/input-frames.npz  frames (869,16,2048);
      pilot A0 winner = log1p, 8 windows
  A1:4 a1-features-004.npy = results/dvsgesture-wsp-5aa1339ab1d27e9e/features-004.npy (869,160000)
  A2:7 a2-features-007.npy = .../dvsgesture-wsp-5aa1339ab1d27e9e/amended-b12/A2/features-007.npy (869,160000)
Liquid column order (harness.evaluate + backends/brainpy._compiled): row = (view 4, window 4, neuron 10000) flattened.
Row order = sorted ibmGestureTrain paths of the train+selection subjects (side_studies/dvsgesture_wsp/data.py
search_data); only file names are listed, no recording is opened. Labels are checked against the npz labels.
All outputs are derived, post hoc, search-train CV. Thresholds marked UNVERIFIED are frozen choices.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from lsm_conference.geometry import _spectrum, effective_rank, participation_ratio, scatter_ratio
from lsm_conference.probes import (grouped_cv, knn_fp, pca_fp, rbf_kernel_ridge_fp, reconstruction_r2, ridge_fp,
                                   ridge_scores, subject_folds)

LAMBDAS = [1e-5, 1e-4, .001, .01, .1, 1., 10., 100., 1000., 10000.]  # pilot harness.LAMBDAS
KS, GAMMAS, WIDTHS, SUBJECTS = (1, 5, 15), (0.1, 1., 10.), (16, 32, 64, 128, 256, 512), (5, 8, 11, 12)
SEED, DRAWS = 20261124, 5
GAIN = 2.0      # UNVERIFIED: accuracy points counted as a gain
R2_HIGH = 0.5   # UNVERIFIED: R^2 counted as "information retained"
SHA = {'A1': '6508eaa272f494957a3625bce5dc40c044c5296ac75efdc41f11593c0eb148ff',
       'A2': '8b3c51a2fcd4d6bb2d75458d033510e45613a2f05589ffb1c767d6345562b094'}


def verdict(p1_gain, p2_high, p3_b, p4_b):
    if not p1_gain and not p2_high:
        return 'compression'
    if p1_gain and (p3_b or p4_b):
        return 'readout limit'
    return 'unresolved'


def _sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load(results, train_root):
    z = np.load(Path(results) / 'a0-input-frames.npz')
    labels, train = z['labels'], z['train']
    keep = {'user03', 'user09', 'user10', 'user21', 'user04', 'user05', 'user06', 'user07', 'user08', 'user11',
            'user12', 'user13', 'user15', 'user16', 'user17', 'user18', 'user19', 'user20', 'user23'}
    paths = [p for p in sorted(Path(train_root).rglob('*.npy')) if re.match(r'(user\d+)_', p.parent.name)[1] in keep]
    if [int(p.stem) for p in paths] != labels.tolist():
        raise ValueError('row order differs from the pilot')
    subjects = np.array([re.match(r'(user\d+)_', p.parent.name)[1] for p in paths])
    a0 = np.log1p(z['frames'].reshape(len(labels), 8, 2, -1).sum(2).reshape(len(labels), -1))
    files = {'A1': Path(results) / 'a1-features-004.npy', 'A2': Path(results) / 'a2-features-007.npy'}
    for k, f in files.items():
        if _sha(f) != SHA[k]:
            raise ValueError(f'{k} feature hash differs from the pilot record')
    x = {'A0': a0[train]} | {k: np.load(f, mmap_mode='r')[train] for k, f in files.items()}
    return x, labels[train], subjects[train]


def block(x):
    """z-score each column on all rows, then scale the block to unit total variance (each block weighs the same).
    Used only inside P1 concatenation; the probes' own fit-only scaler is applied afterwards."""
    x = np.asarray(x, np.float64); sd = x.std(0)
    return (x - x.mean(0)) / np.where(sd > 1e-8, sd, 1.) / np.sqrt(x.shape[1])


def subject_curve(x, y, g, folds, n_subjects, rng):
    """Accuracy when each outer fit uses only n_subjects random fitting subjects; mean over DRAWS."""
    accs = []
    for _ in range(DRAWS):
        correct = total = 0
        for tr, va in folds:
            chosen = rng.choice(sorted(set(g[tr])), n_subjects, replace=False)
            sub = tr[np.isin(g[tr], chosen)]
            correct += np.sum(ridge_fp(LAMBDAS)(x[sub], y[sub], g[sub], x[va]) == y[va]); total += len(va)
        accs.append(correct / total)
    return float(np.mean(accs))


def run(results, train_root, out):
    x, y, g = load(results, train_root)
    folds = subject_folds(y, g, 5, SEED)
    rows, cv = [], lambda fp, m: round(100 * grouped_cv(fp, m, y, g, folds), 2)
    log = lambda **r: (rows.append(r), print(json.dumps(r), flush=True))
    scores = np.zeros((len(y), 11))
    for tr, va in folds:
        scores[va] = ridge_scores(x['A0'][tr], y[tr], g[tr], x['A0'][va], LAMBDAS)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    np.savez(out / 'spectra.npz', **{k: np.sort(_spectrum(x[k]))[::-1] for k in ('A0', 'A1', 'A2')})
    for k in ('A0', 'A1', 'A2'):
        log(probe='geometry', features=k, participation_ratio=participation_ratio(x[k]),
            effective_rank=effective_rank(x[k]), scatter_ratio=scatter_ratio(x[k], y), dims=x[k].shape[1])
    base = {k: {m: cv(fp, x[k]) for m, fp in (('ridge', ridge_fp(LAMBDAS)), ('knn', knn_fp(KS)),
                                             ('rbf', rbf_kernel_ridge_fp(GAMMAS, LAMBDAS)))} for k in x}
    for k, v in base.items():
        log(probe='P3', features=k, **v)
    summary = {}
    for k in ('A1', 'A2'):
        both = np.hstack([block(x['A0']), block(x[k])])
        p1 = cv(ridge_fp(LAMBDAS), both); log(probe='P1', features=f'A0+{k}', ridge=p1, input_only=base['A0']['ridge'])
        p2 = reconstruction_r2(x[k], scores, g, folds, LAMBDAS); log(probe='P2', features=k, r2_to_input_scores=p2)
        pca = {w: cv(pca_fp(w, ridge_fp(LAMBDAS)), x[k]) for w in WIDTHS}; log(probe='P4-pca', features=k, **{f'k{w}': a for w, a in pca.items()})
        rng = np.random.default_rng(SEED)
        subj = {s: round(100 * subject_curve(x[k], y, g, folds, s, rng), 2) for s in SUBJECTS}
        log(probe='P4-subjects', features=k, **{f'subjects{s}': a for s, a in subj.items()})
        summed = np.asarray(x[k]).reshape(len(y), 4, 4, -1).sum(2).reshape(len(y), -1)
        log(probe='P5', features=k, ridge_4_windows=base[k]['ridge'], ridge_1_window=cv(ridge_fp(LAMBDAS), summed))
        nl = lambda f: max(base[f]['knn'], base[f]['rbf']) - base[f]['ridge']
        kbest = max(pca, key=pca.get)
        flags = dict(p1_gain=p1 - base['A0']['ridge'] >= GAIN, p2_high=p2 >= R2_HIGH,
                     p3_b=nl(k) - nl('A0') >= GAIN,
                     p4_b=(kbest <= 128 and pca[kbest] - pca[512] >= GAIN) or subj[12] - subj[11] >= 1.0)
        summary[k] = dict(flags, verdict=verdict(**flags))
        log(probe='verdict', features=k, **summary[k])
    keys = sorted({c for r in rows for c in r}, key=lambda c: (c not in ('probe', 'features'), c))
    with open(out / 'representation.csv', 'w') as f:
        f.write(','.join(keys) + '\n')
        f.writelines(','.join(str(r.get(c, '')) for c in keys) + '\n' for r in rows)
    json.dump({'rows': rows, 'summary': summary, 'label': 'derived, post hoc, search-train CV'},
              open(out / 'representation.json', 'w'), indent=1, default=str)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', required=True)
    ap.add_argument('--train-root', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    run(a.results, a.train_root, a.out)
