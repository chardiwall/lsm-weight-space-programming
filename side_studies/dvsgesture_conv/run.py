"""Side study: trained spiking conv front end (S1) vs conv -> Maass reservoir (S2). Development CV only.

Per outer fold f of protocol/splits.json (5 subject-grouped folds over ibmGestureTrain; ibmGestureTest never read):
the conv layer (conv.py) is trained on fold f's fitting views only, frozen, and run on every development view. Then
  raw     ridge on raw input counts, 4 windows (A0-style reference with this readout; not the pilot A0 setting)
  S1      ridge on conv spike counts, 4 windows
  S2L-N   conv spikes -> liquid L of N neurons -> ridge on window-mean filtered spikes of all neurons (tau_r 20 ms,
          4 windows, identical for every liquid), L in
            M  Maass-style reservoir (protocol/reservoir.json with N, grid and E count replaced; UNVERIFIED grids
               20x20x25 / 20x20x10, 80 % E, lambda 2 kept so in-degree stays near the 500-neuron value)
            K  Kaiser 2017 (kaiser.py), same grid and positions as M
            W  Wijesinghe 2019 (wijesinghe.py)
Readout: lsm_conference.evaluate.fit_readout on fold f's fitting rows (lambda by inner subject-grouped CV), held
rows predicted once; the papers' own readouts are not used (controlled adaptation). g_in is calibrated per fold,
liquid and size by the Phase B rule (median E rate in [5, 50] Hz) on conv input (label-free, all development views).
Outputs under <out>/<seed>/: fold-<f>/{conv-w.npy, conv-train.json, conv-dev.npz, <arm>.json, <arm>/calibration.json},
summary-<sizes>-<liquids>.json. Every step is cached, so a rerun resumes.
"""
import argparse
import fcntl
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # conference-paper/
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from run_arm import LAMBDAS, dev, write  # noqa: E402
from lsm_conference.baselines import calibrate_g_in, input_features  # noqa: E402
from lsm_conference.devdata import load_dev, save_dev  # noqa: E402
from lsm_conference.evaluate import DevData, _scores, fit_readout  # noqa: E402
from lsm_conference.reservoir import ReservoirSpec, make_reservoir  # noqa: E402
from lsm_conference.simulator import run_clips  # noqa: E402
from lsm_conference.splits import SEED, dev_folds, development_records, splits_document  # noqa: E402
from lsm_conference.stats import discordant, mcnemar_exact  # noqa: E402

import kaiser  # noqa: E402
import wijesinghe  # noqa: E402
from conv import encode_clips, train  # noqa: E402

SIZES = {10000: (20, 20, 25), 4000: (20, 20, 10)}
LIQUIDS = ('M', 'K', 'W')
WINDOWS, CALIBRATION_RECORDINGS = 4, 20


def log(msg):
    print(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} {msg}', flush=True)


def once(path, fn):
    if not path.exists():
        t = time.perf_counter(); log(f'start {path.parent.name}/{path.stem}')
        tmp = path.with_suffix('.tmp')
        write(tmp, {'pred': np.asarray(fn()).tolist()}); tmp.rename(path)  # atomic: a second process may read it
        log(f'done {path.parent.name}/{path.stem} in {time.perf_counter() - t:.0f} s')
    return np.array(json.loads(path.read_text())['pred'])


def held(x, data, tr, va):
    """x (R, V, D) -> predicted labels of the held recordings va."""
    mu, sd, w, b, _ = fit_readout(x, data.labels, data.subjects, tr, LAMBDAS)
    return _scores((x[va] - mu) / sd, w, b).argmax(1)


def conv_dev(data, tr, seed, fd):
    path = fd / 'conv-dev.npz'
    with open(fd / 'conv.lock', 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # one process per fold trains the conv; others wait, then load it
        if not path.exists():
            _train_conv(data, tr, seed, fd, path)
    return load_dev(path)


def _train_conv(data, tr, seed, fd, path):
    log(f'conv training {fd.name}')
    views = [r * data.views + v for r in tr for v in range(data.views)]
    t = time.perf_counter()
    w, hist = train([data.clips[i] for i in views], np.repeat(data.labels[tr], data.views), seed)
    clips = encode_clips(w, data.clips, data.durations_ms)
    rates = sum(np.asarray(c.sum(0)).ravel() for c in clips) / (np.sum(data.durations_ms) * .001)
    np.save(fd / 'conv-w.npy', w)
    write(fd / 'conv-train.json', {'loss': hist, 'seconds': time.perf_counter() - t,
                                   'mean_rate_hz': float(rates.mean()), 'silent_channels': int((rates == 0).sum())})
    save_dev(str(path) + '.tmp.npz', DevData(clips, data.durations_ms, data.labels, data.subjects, data.views), rates)
    Path(str(path) + '.tmp.npz').rename(path)
    log(f'conv {fd.name}: mean rate {rates.mean():.2f} Hz, silent {int((rates == 0).sum())}, '
        f'nnz {sum(c.nnz for c in clips)}')


def liquid(kind, base, n, rates, seed):
    """-> make(g_in) -> liquid, simulate(liquid, clips, durations_ms, batch, precision) -> (features, counts)."""
    spec, j = replace(base, n=n, grid=SIZES[n], n_excitatory=4 * n // 5), len(rates)
    if kind == 'M':
        model = spec.model(windows=WINDOWS)
        return (lambda g: make_reservoir(replace(spec, g_in=g), rates, seed),
                lambda liq, c, d, b, p: run_clips(c, d, liq, model, b, p))
    if kind == 'K':
        return lambda g: kaiser.make_kaiser(spec, j, seed, g), kaiser.run
    return lambda g: wijesinghe.make_wijesinghe(n, j, seed, g), wijesinghe.run


def calibrated(make, simulate, data, path, batch, precision):
    if path.exists():
        return json.loads(path.read_text())['g_in']
    pick = np.random.default_rng(SEED).permutation(len(data.labels))[:CALIBRATION_RECORDINGS]
    idx = [r * data.views + v for r in pick for v in range(data.views)]
    clips, durs = [data.clips[i] for i in idx], [data.durations_ms[i] for i in idx]

    def measure(liq):
        _, counts = simulate(liq, clips, durs, batch, precision)
        return float(np.median((counts.sum(0) / (np.sum(durs) * .001))[liq.excitatory]))
    g, hist = calibrate_g_in(make, measure, 5., 50.)
    write(path, {'g_in': g, 'history': hist, 'recordings': pick.tolist(),
                 'rule': 'median E rate in [5, 50] Hz on 20 fixed development recordings (UNVERIFIED)'})
    return g


def s2(kind, base, n, data, rates, seed, tr, va, d, batch, precision):
    make, simulate = liquid(kind, base, n, rates, seed)
    g = calibrated(make, simulate, data, d / 'calibration.json', batch, precision)
    feats, _ = simulate(make(g), data.clips, data.durations_ms, batch, precision)
    return held(feats.reshape(len(data.labels), data.views, -1).astype(np.float64), data, tr, va)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-root', required=True, help='.../DVSGesture/ibmGestureTrain')
    ap.add_argument('--local', required=True, help='fast local dir; dev.npz cache shared with Phase B')
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--sizes', type=int, nargs='+', default=[10000, 4000], choices=sorted(SIZES))
    ap.add_argument('--liquids', nargs='+', default=list(LIQUIDS), choices=LIQUIDS)
    ap.add_argument('--batch-size', type=int, default=8, help='reservoir clips per GPU batch')
    ap.add_argument('--precision', default='float32', choices=['float32', 'float64'])
    ap.add_argument('--spec', default=str(ROOT / 'protocol/reservoir.json'))
    ap.add_argument('--splits', default=str(ROOT / 'protocol/splits.json'))
    a = ap.parse_args(argv)
    records, split = development_records(a.train_root), json.loads(Path(a.splits).read_text())
    if [r['path'] for r in records] != split['recordings'] or splits_document(records)['sha256'] != split['sha256']:
        raise ValueError('development listing differs from protocol/splits.json')
    data, _ = dev(a.local, a.train_root)
    if data.subjects.tolist() != [r['subject'] for r in records] or data.labels.tolist() != [r['label'] for r in records]:
        raise ValueError('cached development rows differ from protocol/splits.json')
    folds = dev_folds([{'path': str(i), 'subject': r['subject'], 'label': r['label']} for i, r in enumerate(records)])
    out, base = Path(a.out) / str(a.seed), ReservoirSpec.from_json(a.spec)
    s2_arms = [(k, n) for n in a.sizes for k in a.liquids]
    arms = ['raw', 'S1'] + [f'S2{k}-{n}' for k, n in s2_arms]
    pred = {k: np.full(len(data.labels), -1) for k in arms}
    raw = input_features(data.clips, data.views, WINDOWS, 'count')
    for f, (tr, va) in enumerate(folds):
        fd = out / f'fold-{f}'; fd.mkdir(parents=True, exist_ok=True)
        pred['raw'][va] = once(fd / 'raw.json', lambda: held(raw, data, tr, va))
        conv, rates = conv_dev(data, tr, a.seed, fd)
        pred['S1'][va] = once(fd / 'S1.json', lambda: held(input_features(conv.clips, conv.views, WINDOWS, 'count'),
                                                           conv, tr, va))
        for k, n in s2_arms:
            arm = f'S2{k}-{n}'
            pred[arm][va] = once(fd / f'{arm}.json', lambda: s2(k, base, n, conv, rates, a.seed, tr, va, fd / arm,
                                                                a.batch_size, a.precision))
        print(f'fold {f} done', flush=True)
    ok = {k: p == data.labels for k, p in pred.items()}
    pairs = [('S1', 'raw')] + [(k, 'S1') for k in arms[2:]]
    summary = out / f"summary-{'_'.join(map(str, a.sizes))}-{''.join(a.liquids)}.json"
    write(summary, {
        'cv_accuracy': {k: float(v.mean()) for k, v in ok.items()},
        'mcnemar_exact': {f'{x} vs {y}': mcnemar_exact(*discordant(ok[x], ok[y])) for x, y in pairs},
        'label': 'development CV, recording level, one seed; exploratory, no correction for multiple comparisons'})
    print(json.dumps(json.loads(summary.read_text())['cv_accuracy']))


if __name__ == '__main__':
    main()
