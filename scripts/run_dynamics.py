"""B12: representation and dynamics of O, T and the selected C and L reservoirs per seed (development data, descriptive).

Per graph: A2 probes P1 (input + liquid), P2 (R^2 to input OOF scores), P3 (kNN / RBF), P4 (PCA widths), P5 (windows
summed), a 16-window readout; E/I rates and silent fraction; mean pairwise Pearson r of 10 ms spike counts and
reliability under Gaussian input jitter (sigma 1 ms, UNVERIFIED; 2 repeats) on 50 recordings; paired-history memory
(500 ms prefixes from two recordings, one shared 1,000 ms suffix; RMS end-state voltage distance) against w_rec = 0.
Writes <run-root>/<seed>/dynamics.json.
"""
import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from lsm_conference.baselines import input_features, scaled
from lsm_conference.dynamics import history_difference, jitter_clip, pairwise_correlation, reliability
from lsm_conference.evaluate import readout_cv
from lsm_conference.patch import patched_graph
from lsm_conference.probes import grouped_cv, knn_fp, pca_fp, rbf_kernel_ridge_fp, reconstruction_r2, ridge_fp, ridge_scores
from lsm_conference.reservoir import ReservoirSpec, edge_table, make_reservoir
from lsm_conference.simulator import run_clips, simulate
from lsm_conference.splits import SEED, dev_folds

LAMBDAS = [1e-5, 1e-4, .001, .01, .1, 1., 10., 100., 1000., 10000.]
N_SAMPLE, PREFIX, SUFFIX = 50, 500, 1000


def liquid(data, g, model):
    f, counts = run_clips(data.clips, data.durations_ms, g, model, 64, 'float64')
    return f.reshape(len(data.labels), data.views, -1), counts


def probes(x, inp, y, g, folds, windows):
    flat, fin = x.reshape(len(y), -1), inp.reshape(len(y), -1)
    cv = lambda fp, m: round(100 * grouped_cv(fp, m, y, g, folds), 2)
    scores = np.zeros((len(y), 11))
    for tr, va in folds:
        scores[va] = ridge_scores(fin[tr], y[tr], g[tr], fin[va], LAMBDAS)
    weights = np.r_[np.full(fin.shape[1], fin.shape[1] ** -.5), np.full(flat.shape[1], flat.shape[1] ** -.5)]
    summed = x.reshape(len(y), x.shape[1], windows, -1).sum(2).reshape(len(y), -1)
    return {'ridge_view_summed': round(100 * np.mean(readout_cv(x, y, g, folds, LAMBDAS) == y), 2),
            'P1_input': cv(ridge_fp(LAMBDAS), fin), 'P1_input_plus_liquid': cv(ridge_fp(LAMBDAS, weights), np.hstack([fin, flat])),
            'P2_r2': reconstruction_r2(flat, scores, g, folds, LAMBDAS),
            'P3_ridge': cv(ridge_fp(LAMBDAS), flat), 'P3_knn': cv(knn_fp((1, 5, 15)), flat),
            'P3_rbf': cv(rbf_kernel_ridge_fp((.1, 1., 10.), LAMBDAS), flat),
            'P4_pca': {k: cv(pca_fp(k, ridge_fp(LAMBDAS)), flat) for k in (16, 32, 64, 128, 256, 512)},
            'P5_one_window': cv(ridge_fp(LAMBDAS), summed)}


def dynamics(data, g, model, rng):
    pick = rng.choice(len(data.labels), N_SAMPLE, replace=False)
    clips = [data.clips[r * data.views] for r in pick]; durs = [data.durations_ms[r * data.views] for r in pick]
    drives = np.stack([np.asarray(c @ g.w_in.T) for c in clips])
    spikes = simulate(drives, np.array(durs) * .001, g.w_rec, model, 'float64', trace=True)['fired']
    corr = [pairwise_correlation(s, 10) for s in spikes]
    reps = [run_clips([jitter_clip(c, 1., rng) for c in clips], durs, g, model, 50, 'float64')[0] for _ in range(2)]
    mem = {}
    for name, w in (('reservoir', g.w_rec), ('w_rec_zero', np.zeros_like(g.w_rec))):
        d = [history_difference(drives[i, :PREFIX], drives[i + 1, :PREFIX], drives[i + 2, PREFIX:PREFIX + SUFFIX], w, model)
             for i in range(0, N_SAMPLE - 2, 3)]
        mem[name] = float(np.mean([np.sqrt(np.mean(x ** 2)) for x in d]))
    return {'pearson_10ms': float(np.nanmean([c for c in corr if c is not None])), 'jitter_reliability': reliability(*reps),
            'history_rms_v': mem}


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ('--seed', '--run-root', '--dev-cache'):
        ap.add_argument(k, required=True)
    ap.add_argument('--spec', default='protocol/reservoir.json')
    a = ap.parse_args(argv)
    from lsm_conference.devdata import load_dev
    data, rates = load_dev(a.dev_cache); seed = int(a.seed); run = Path(a.run_root) / str(seed)
    folds = dev_folds([{'path': str(i), 'subject': s, 'label': int(l)} for i, (s, l) in enumerate(zip(data.subjects, data.labels))])
    spec = ReservoirSpec.from_json(a.spec)
    spec = replace(spec, g_in=json.loads((run / 'calibration.json').read_text())['g_in']); model = spec.model()
    o = make_reservoir(spec, rates, seed); t = json.loads((run / 'T/selected.json').read_text())
    tg = scaled(o, t['w_in'], t['w_rec']); graphs = {'O': o, 'T': tg}
    for arm in ('C', 'L'):
        if (run / arm / 'selected_cum.npy').exists():
            graphs[arm] = patched_graph(tg, edge_table(tg), np.load(run / arm / 'selected_cum.npy'))
    sel = json.loads((Path(a.run_root) / '0/input/selected.json').read_text()) if (Path(a.run_root) / '0/input/selected.json').exists() \
        else {'transform': 'log1p', 'windows': 4}
    inp = input_features(data.clips, data.views, sel['windows'], sel['transform'])
    out = {}
    for arm, g in graphs.items():
        x, counts = liquid(data, g, model)
        rate = counts.sum(0) / (np.sum(data.durations_ms) * .001)
        x16, _ = liquid(data, g, replace(model, windows=16))
        out[arm] = {'rate_e_hz': float(rate[g.excitatory].mean()), 'rate_i_hz': float(rate[~g.excitatory].mean()),
                    'silent_fraction': float(np.mean(rate == 0)),
                    'ridge_16_windows': round(100 * np.mean(readout_cv(x16, data.labels, data.subjects, folds, LAMBDAS) == data.labels), 2),
                    **probes(x, inp, data.labels, data.subjects, folds, model.windows),
                    **dynamics(data, g, model, np.random.default_rng([SEED, seed]))}
        (run / 'dynamics.json').write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, default=str)[:2000])


if __name__ == '__main__':
    main()
