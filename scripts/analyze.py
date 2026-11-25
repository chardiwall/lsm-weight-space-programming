"""B11: verdict from paper/followup/test_predictions.csv. Writes paper/followup/analysis.json and prints a summary.

Primary L - T; secondaries L - C, L - H, L - R (one-sided bootstrap p, Holm over three); descriptive T - O and
per-seed McNemar. The narrative REPORT.md is written from analysis.json.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from lsm_conference.analysis import hierarchical_bootstrap, holm, paired_difference, verdict
from run_test import ARMS, file_sha256
from lsm_conference.stats import discordant, mcnemar_exact


def load(path):
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows or {r['arm'] for r in rows} != set(ARMS):
        raise ValueError('incomplete predictions: all six arms are required')
    recs = sorted({r['recording'] for r in rows})
    seeds = sorted({int(r['seed']) for r in rows})
    idx = {r: i for i, r in enumerate(recs)}
    seed_index = {seed: i for i, seed in enumerate(seeds)}
    metadata = {}
    seen = set()
    correct = {arm: np.zeros((len(seeds), len(recs)), bool) for arm in ARMS}
    for r in rows:
        rec, arm, seed = r['recording'], r['arm'], int(r['seed'])
        label, pred = int(r['label']), int(r['prediction'])
        pair = (r['subject'], label)
        if metadata.setdefault(rec, pair) != pair or not (0 <= label < 11 and 0 <= pred < 11):
            raise ValueError(f'invalid label, prediction or subject for {rec}')
        key = (seed, arm, rec)
        if key in seen:
            raise ValueError(f'duplicate prediction: {key}')
        seen.add(key)
        correct[arm][seed_index[seed], idx[rec]] = pred == label
    if len(seen) != len(seeds) * len(ARMS) * len(recs):
        raise ValueError('incomplete predictions: missing arm, seed or recording cells')
    manifest = Path(path).with_name('test_manifest.json')
    if Path(path).name == 'test_predictions.csv' or manifest.exists():
        meta = json.loads(manifest.read_text())
        if (meta['predictions_sha256'] != file_sha256(path) or set(meta['arms']) != set(ARMS)
                or meta['seeds'] != seeds or meta['recordings'] != len(recs)
                or meta['subjects'] != sorted({s for s, _ in metadata.values()})):
            raise ValueError('predictions differ from the scoring manifest')
    return correct, np.array([metadata[r][0] for r in recs]), seeds


def main(pred='paper/followup/test_predictions.csv', out='paper/followup/analysis.json'):
    correct, subjects, seeds = load(pred)
    primary = hierarchical_bootstrap(correct['L'], correct['T'], subjects)
    sec = {x: hierarchical_bootstrap(correct['L'], correct[x], subjects) for x in ('C', 'H', 'R')}
    adj = dict(zip(sec, holm([s['p_one_sided'] for s in sec.values()])))
    doc = {
        'seeds': seeds, 'recordings': int(correct['T'].shape[1]),
        'accuracy': {a: float(100 * c.mean()) for a, c in correct.items()},
        'per_seed_accuracy': {a: (100 * c.mean(1)).tolist() for a, c in correct.items()},
        'primary_L_minus_T': primary, 'verdict': verdict(primary['estimate'], primary['lo']),
        'secondary': {f'L-{x}': sec[x] | {'p_holm': float(adj[x])} for x in sec},
        'llm_specific_credit': all(sec[x]["estimate"] > 0 and adj[x] < .05 for x in sec),
        'T_minus_O': paired_difference(correct['T'], correct['O']),
        'per_seed_mcnemar_L_vs_T': [mcnemar_exact(*discordant(correct['L'][i], correct['T'][i])) for i in range(len(seeds))],
        'label': 'derived from measured predictions on the official test, scored once',
    }
    Path(out).write_text(json.dumps(doc, indent=1))
    print(json.dumps({k: doc[k] for k in ('accuracy', 'verdict', 'llm_specific_credit')}, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:])
