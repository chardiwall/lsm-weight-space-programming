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
from lsm_conference.stats import discordant, mcnemar_exact


def load(path):
    rows = list(csv.DictReader(open(path)))
    recs = sorted({r['recording'] for r in rows}); seeds = sorted({int(r['seed']) for r in rows})
    idx = {r: i for i, r in enumerate(recs)}
    subj = {r['recording']: r['subject'] for r in rows}; lab = {r['recording']: int(r['label']) for r in rows}
    arms = sorted({r['arm'] for r in rows}); correct = {a: np.zeros((len(seeds), len(recs)), bool) for a in arms}
    for r in rows:
        correct[r['arm']][seeds.index(int(r['seed'])), idx[r['recording']]] = int(r['prediction']) == lab[r['recording']]
    return correct, np.array([subj[r] for r in recs]), seeds


def main(pred='paper/followup/test_predictions.csv', out='paper/followup/analysis.json'):
    correct, subjects, seeds = load(pred)
    primary = hierarchical_bootstrap(correct['L'], correct['T'], subjects)
    sec = {x: hierarchical_bootstrap(correct['L'], correct[x], subjects) for x in ('C', 'H', 'R') if x in correct}
    adj = dict(zip(sec, holm([s['p_one_sided'] for s in sec.values()]))) if sec else {}
    doc = {
        'seeds': seeds, 'recordings': int(correct['T'].shape[1]),
        'accuracy': {a: float(100 * c.mean()) for a, c in correct.items()},
        'per_seed_accuracy': {a: (100 * c.mean(1)).tolist() for a, c in correct.items()},
        'primary_L_minus_T': primary, 'verdict': verdict(primary['estimate'], primary['lo']),
        'secondary': {f'L-{x}': sec[x] | {'p_holm': float(adj[x])} for x in sec},
        'llm_specific_credit': bool(sec) and all(adj[x] < .05 for x in sec),
        'T_minus_O': paired_difference(correct['T'], correct['O']),
        'per_seed_mcnemar_L_vs_T': [mcnemar_exact(*discordant(correct['L'][i], correct['T'][i])) for i in range(len(seeds))],
        'label': 'derived from measured predictions on the official test, scored once',
    }
    Path(out).write_text(json.dumps(doc, indent=1))
    print(json.dumps({k: doc[k] for k in ('accuracy', 'verdict', 'llm_specific_credit')}, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:])
