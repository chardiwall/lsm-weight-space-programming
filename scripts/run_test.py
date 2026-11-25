"""B10: score the official test once. Refit each arm's readout on all development recordings and predict every test
recording. Refuses to run unless the test release is unlocked (splits.load_test_release).

Writes <out>/test_predictions.csv: recording, subject, label, seed, arm, prediction.
"""
import argparse
import csv
import hashlib
import os
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from lsm_conference.baselines import pick_t, scaled
from lsm_conference.devdata import CLIP_MS, FACTOR, FRAME_WINDOWS, VIEWS, load_dev
from lsm_conference.encode import encode
from lsm_conference.evaluate import _scores, fit_readout, weight_sha256
from lsm_conference.patch import patched_graph
from lsm_conference.reservoir import ReservoirSpec, edge_table, make_reservoir
from lsm_conference.simulator import run_clips
from lsm_conference.splits import load_test_release

ARMS = ('O', 'T', 'C', 'R', 'H', 'L')
TEST_SUBJECTS = {f'user{s}' for s in range(24, 30)}
TEST_RECORDINGS = 264


def file_sha256(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def graphs(run, seed, spec, rates, budget):
    base = run / str(seed)
    rows, selected = {}, {}
    for arm in ARMS:
        directory = base / arm
        with (directory / 'ledger.jsonl').open() as f:
            rows[arm] = [json.loads(line) for line in f]
        expected = {'O': 1, 'T': 25}.get(arm, budget)
        if [r['index'] for r in rows[arm]] != list(range(expected)):
            raise ValueError(f'incomplete candidates: seed {seed}, arm {arm}, expected {expected} ledger entries')
        selected[arm] = json.loads((directory / 'selected.json').read_text())
    g_in = json.loads((base / 'calibration.json').read_text())['g_in']
    o = make_reservoir(replace(spec, g_in=g_in), rates, seed)
    t = selected['T']
    params = {'w_in': t['w_in'], 'w_rec': t['w_rec']}
    tg = scaled(o, params['w_in'], params['w_rec'])
    t_scores = [((r['params']['w_in'], r['params']['w_rec']), r['cv_accuracy']) for r in rows['T']]
    if pick_t(t_scores) != (params['w_in'], params['w_rec']):
        raise ValueError(f'tuned candidate differs from ledger: seed {seed}')
    t_row, = [r for r in rows['T'] if r['params'] == params]
    out = {'O': o, 'T': tg}
    hashes = {'O': rows['O'][0]['weight_sha256'], 'T': t_row['weight_sha256']}
    edges = edge_table(tg)
    for arm in ARMS[2:]:
        choice = selected[arm]
        if choice['budget'] != budget or choice['start'] != 'T':
            raise ValueError(f'incomplete candidates: seed {seed}, arm {arm} differs from frozen budget or start')
        best = t_row
        best_index = -1
        for row in rows[arm]:
            if row['cv_accuracy'] is not None and row['cv_accuracy'] > best['cv_accuracy']:
                best, best_index = row, row['index']
        if choice['index'] != best_index or choice['cv_accuracy'] != best['cv_accuracy']:
            raise ValueError(f'selected candidate differs from ledger: seed {seed}, arm {arm}')
        cum = np.load(base / arm / 'selected_cum.npy', allow_pickle=False)
        out[arm] = patched_graph(tg, edges, cum)
        hashes[arm] = best['weight_sha256']
    for arm, graph in out.items():
        if weight_sha256(graph, spec.model()) != hashes[arm]:
            raise ValueError(f'selected weight hash differs from ledger: seed {seed}, arm {arm}')
    return out


def features(clips, durs, g, model, views):
    f, _ = run_clips(clips, durs, g, model, 64, 'float64')
    return f.reshape(len(clips) // views, views, -1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--dvs-root', required=True); ap.add_argument('--repo', default='.')
    ap.add_argument('--run-root', required=True); ap.add_argument('--dev-cache', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--spec')
    ap.add_argument('--test-archive', help='original official archive, used to record its SHA-256')
    a = ap.parse_args(argv)
    paths = load_test_release(a.dvs_root, a.repo)            # raises RuntimeError('test release sealed')
    frozen = json.loads((Path(a.repo) / 'protocol/frozen.json').read_text())
    spec_path = Path(a.spec) if a.spec else Path(a.repo) / 'protocol/reservoir.json'
    if file_sha256(spec_path) != frozen['reservoir_sha256']:
        raise ValueError('reservoir specification differs from the frozen protocol')
    spec = ReservoirSpec.from_json(spec_path)
    model = spec.model()
    lambdas = frozen['unverified']['lambdas']
    run_root, out = Path(a.run_root), Path(a.out)
    final = out / 'test_predictions.csv'
    manifest = out / 'test_manifest.json'
    lock = run_root / 'official-test-started.json'
    if final.exists() or manifest.exists() or lock.exists():
        raise FileExistsError('official test already started or scored for this run')
    data, rates = load_dev(a.dev_cache)
    candidates = {}
    for seed in frozen['seeds']:
        try:
            candidates[seed] = graphs(run_root, seed, spec, rates, frozen['budget'])
        except FileNotFoundError as exc:
            raise ValueError(f'incomplete candidates: missing artifact for seed {seed}') from exc
        if set(candidates[seed]) != set(ARMS):
            raise ValueError(f'incomplete candidates: seed {seed} requires all six arms')
    split = json.loads((Path(a.repo) / 'protocol/splits.json').read_text())
    split_hash = split.pop('sha256')
    if split_hash != frozen['splits_sha256'] or split_hash != hashlib.sha256(
            json.dumps(split, sort_keys=True).encode()).hexdigest():
        raise ValueError('development split differs from the frozen protocol')
    expected_subjects, expected_labels = zip(*[(Path(r).parent.name.split('_')[0], int(Path(r).stem))
                                               for r in split['recordings']])
    if (data.subjects.tolist() != list(expected_subjects) or data.labels.tolist() != list(expected_labels)
            or data.views != VIEWS):
        raise ValueError('development cache does not match the frozen split')
    names = [f'{p.parent.name}/{p.name}' for p in paths]
    subjects = [p.parent.name.split('_')[0] for p in paths]
    labels = [int(p.stem) for p in paths]
    if (len(names) != TEST_RECORDINGS or len(set(names)) != len(names)
            or set(subjects) != TEST_SUBJECTS or set(labels) != set(range(11))):
        raise ValueError('official test listing differs from the expected cohort')
    if a.test_archive is None:
        ap.error('--test-archive is required to record the official archive checksum')
    metadata = {'recordings': len(names), 'subjects': sorted(set(subjects)), 'seeds': sorted(candidates),
                'arms': list(ARMS), 'archive_sha256': file_sha256(a.test_archive)}
    out.mkdir(parents=True, exist_ok=True)
    temporary = final.with_suffix('.csv.partial')
    with lock.open('x') as f:
        json.dump(metadata, f)
        f.flush()
        os.fsync(f.fileno())
    clips, durs = [], []
    for p in paths:
        _, c, d, _ = encode(np.load(p, allow_pickle=False), FACTOR, FRAME_WINDOWS, CLIP_MS, VIEWS)
        clips += c
        durs += d
    with temporary.open('x', newline='') as f:
        w = csv.writer(f)
        w.writerow(['recording', 'subject', 'label', 'seed', 'arm', 'prediction'])
        for seed, group in candidates.items():
            for arm, graph in group.items():
                x = features(data.clips, data.durations_ms, graph, model, data.views)
                mu, sd, wr, b, _ = fit_readout(x, data.labels, data.subjects, np.arange(len(data.labels)), lambdas)
                pred = _scores((features(clips, durs, graph, model, VIEWS) - mu) / sd, wr, b).argmax(1)
                w.writerows([n, s, l, seed, arm, int(p)] for n, s, l, p in zip(names, subjects, labels, pred, strict=True))
    metadata['predictions_sha256'] = file_sha256(temporary)
    os.link(temporary, final)
    temporary.unlink()
    with manifest.open('x') as f:
        json.dump(metadata, f)


if __name__ == '__main__':
    main()
