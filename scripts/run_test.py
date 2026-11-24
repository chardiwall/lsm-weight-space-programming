"""B10: score the official test once. Refit each arm's readout on all development recordings and predict every test
recording. Refuses to run unless the test release is unlocked (splits.load_test_release).

Writes <out>/test_predictions.csv: recording, subject, label, seed, arm, prediction.
"""
import argparse
import csv
import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np

from lsm_conference.baselines import scaled
from lsm_conference.devdata import CLIP_MS, FACTOR, FRAME_WINDOWS, VIEWS, load_dev
from lsm_conference.encode import encode
from lsm_conference.evaluate import _scores, fit_readout
from lsm_conference.patch import patched_graph
from lsm_conference.reservoir import ReservoirSpec, edge_table, make_reservoir
from lsm_conference.simulator import run_clips
from lsm_conference.splits import load_test_release

LAMBDAS = [1e-5, 1e-4, .001, .01, .1, 1., 10., 100., 1000., 10000.]
ARMS = ('O', 'T', 'C', 'R', 'H', 'L')


def graphs(run, seed, spec, rates):
    g_in = json.loads((run / str(seed) / 'calibration.json').read_text())['g_in']
    o = make_reservoir(replace(spec, g_in=g_in), rates, seed)
    t = json.loads((run / str(seed) / 'T/selected.json').read_text()); tg = scaled(o, t['w_in'], t['w_rec'])
    out = {'O': o, 'T': tg}
    for arm in ARMS[2:]:
        cum = run / str(seed) / arm / 'selected_cum.npy'
        if cum.exists():
            out[arm] = patched_graph(tg, edge_table(tg), np.load(cum))
    return out


def features(clips, durs, g, model, views):
    f, _ = run_clips(clips, durs, g, model, 64, 'float64')
    return f.reshape(len(clips) // views, views, -1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--dvs-root', required=True); ap.add_argument('--repo', default='.')
    ap.add_argument('--run-root', required=True); ap.add_argument('--dev-cache', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--spec', default='protocol/reservoir.json')
    a = ap.parse_args(argv)
    paths = load_test_release(a.dvs_root, a.repo)            # raises RuntimeError('test release sealed')
    frozen = json.loads((Path(a.repo) / 'protocol/frozen.json').read_text())
    data, rates = load_dev(a.dev_cache); spec = ReservoirSpec.from_json(a.spec); model = spec.model()
    clips, durs, labels, subjects, names = [], [], [], [], []
    for p in paths:
        _, c, d, _ = encode(np.load(p, allow_pickle=False), FACTOR, FRAME_WINDOWS, CLIP_MS, VIEWS)
        clips += c; durs += d; labels.append(int(p.stem))
        subjects.append(re.fullmatch(r'(user\d+)_.+', p.parent.name)[1]); names.append(f'{p.parent.name}/{p.name}')
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / 'test_predictions.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['recording', 'subject', 'label', 'seed', 'arm', 'prediction'])
        for seed in frozen['seeds']:
            for arm, g in graphs(Path(a.run_root), seed, spec, rates).items():
                x = features(data.clips, data.durations_ms, g, model, data.views)
                mu, sd, wr, b, _ = fit_readout(x, data.labels, data.subjects, np.arange(len(data.labels)), LAMBDAS)
                pred = _scores((features(clips, durs, g, model, VIEWS) - mu) / sd, wr, b).argmax(1)
                w.writerows([n, s, l, seed, arm, int(p)] for n, s, l, p in zip(names, subjects, labels, pred))
                f.flush()
    (out / 'test_manifest.json').write_text(json.dumps({'recordings': len(paths), 'subjects': sorted(set(subjects))}))


if __name__ == '__main__':
    main()
