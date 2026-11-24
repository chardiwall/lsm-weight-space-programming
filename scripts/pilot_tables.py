"""A1: pilot result tables from the closed 10,000-neuron DVS Gesture study (post hoc, no new search).

Sources (relative to the pilot root, the parent `lsm-search` workspace):
results/dvsgesture-wsp-phase3/{summary,manifest,confirmation-A*}.json, results/dvsgesture-wsp-exploratory/summary.json,
A2 and A1 evaluation-NNN.json ledgers, side_studies/dvsgesture_wsp/{candidate,followup}_NNN.md.
Accuracies are measured; intervals, differences and p values are derived.
"""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from lsm_conference.stats import discordant, mcnemar_exact, wilson

ARMS = ('A0', 'A1', 'A2')


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def _subject(path):
    return re.search(r'(user\d+)_', path).group(1)


def _paired(name, labels, first, second, label):
    a, b = np.asarray(first) == labels, np.asarray(second) == labels
    only_a, only_b = discordant(a, b)
    return {'comparison': name, 'scope': label, 'n': len(labels), 'first_correct': int(a.sum()),
            'second_correct': int(b.sum()), 'difference_points': round(100 * (a.mean() - b.mean()), 3),
            'only_first': only_a, 'only_second': only_b, 'mcnemar_exact_p': round(mcnemar_exact(only_a, only_b), 5)}


def _first_line(md):
    if not md.exists():
        return ''
    head = md.read_text().splitlines()[0].lstrip('# ')
    return head.split(':', 1)[-1].strip()


def _trajectory(files, change, out):
    rows, best = [], -1.0
    for f in files:
        d = json.loads(f.read_text())
        if d.get('status') != 'complete':
            continue  # A1 slot 12 was never completed (budget 12, trials 0-11)
        kept = d.get('kept', d['accuracy'] > best)
        best = max(best, d['accuracy'])
        rows.append({'trial': d['trial'], 'parent': d.get('parent_trial', d.get('incumbent_trial', '')), 'kept': kept,
                     'selection_correct': d['correct'], 'selection_total': d['total'],
                     'selection_accuracy': round(d['accuracy'], 5), 'spike_rate_hz': round(d['spike_rate_hz'], 2),
                     'change': change(f, d)})
    if rows:
        _write(out, rows)


def pilot_tables(pilot_root, out):
    root, out = Path(pilot_root), Path(out)
    p3 = root / 'results/dvsgesture-wsp-phase3'
    summary = json.loads((p3 / 'summary.json').read_text())
    conf = {a: json.loads((p3 / f'confirmation-{a}.json').read_text()) for a in ARMS}
    paths = json.loads((p3 / 'manifest.json').read_text())['confirmation_paths']
    labels = np.asarray(conf['A0']['labels'])
    arms = []
    for a in ARMS:
        s, c = summary[a], conf[a]
        k = int(np.sum(np.asarray(c['predictions']) == labels)); lo, hi = wilson(k, len(labels))
        arms.append({'arm': a, 'selection_accuracy': round(s['selection_accuracy'], 5), 'confirmation_correct': k,
                     'confirmation_total': len(labels), 'confirmation_accuracy': round(k / len(labels), 5),
                     'wilson_lo': round(lo, 5), 'wilson_hi': round(hi, 5), 'evaluations': s['evaluations_used'],
                     'gpu_hours': round(s['search_evaluation_wall_s'] / 3600, 3),
                     'spike_rate_hz': '' if s['spike_rate_hz'] is None else round(s['spike_rate_hz'], 2)})
    _write(out / 'arms.csv', arms)
    subjects = np.array([_subject(p) for p in paths])
    per = []
    for a in ARMS:
        ok = np.asarray(conf[a]['predictions']) == labels
        for u in sorted(set(subjects)):
            m = subjects == u
            per.append({'arm': a, 'subject': u, 'correct': int(ok[m].sum()), 'total': int(m.sum()),
                        'accuracy': round(float(ok[m].mean()), 5)})
    _write(out / 'per_subject.csv', per)
    pred = {a: conf[a]['predictions'] for a in ARMS}
    paired = [_paired('A2-A1', labels, pred['A2'], pred['A1'], 'confirmation, pre-specified'),
              _paired('A2-A0', labels, pred['A2'], pred['A0'], 'confirmation, post hoc')]
    ex = root / 'results/dvsgesture-wsp-exploratory/summary.json'
    if ex.exists():
        e = json.loads(ex.read_text()); el = np.asarray(e['labels'])
        for x in ('A1', 'A0'):
            paired.append(_paired('A2-' + x, el, e['arms']['A2']['predictions'], e['arms'][x]['predictions'],
                                  'exploratory re-split (held subjects fitted phase-2 readouts)'))
    _write(out / 'paired.csv', paired)
    side = root / 'side_studies/dvsgesture_wsp'
    a2 = root / 'results/dvsgesture-wsp-a2-results'
    _trajectory(sorted(a2.glob('evaluation-*.json')),
                lambda f, d: _first_line(side / f'candidate_{d["trial"]:03d}.md'), out / 'trajectory_A2.csv')
    _trajectory(sorted((a2 / 'A2x').glob('evaluation-*.json')),
                lambda f, d: 'exploratory A2x: ' + _first_line(side / f'followup_{d["trial"]:03d}.md'),
                out / 'trajectory_A2x.csv')
    _trajectory(sorted((root / 'results/dvsgesture-wsp-5aa1339ab1d27e9e').glob('evaluation-*.json')),
                lambda f, d: f'random draw seed {d["graph_seed"]}: ' + ', '.join(f'{k}={v:.3g}' for k, v in d['theta'].items()),
                out / 'trajectory_A1.csv')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--pilot-root', default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument('--out', default=str(Path(__file__).resolve().parents[1] / 'paper/pilot'))
    a = ap.parse_args()
    pilot_tables(a.pilot_root, a.out)
