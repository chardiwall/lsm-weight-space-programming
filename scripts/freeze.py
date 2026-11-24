"""B8: write protocol/frozen.json from measured per-evaluation cost. Usage: python scripts/freeze.py <ledger.jsonl>...

t = mean wall seconds per evaluation over the given ledgers / 3600 (one GPU per job, so wall = GPU allocation).
"""
import hashlib
from datetime import UTC, datetime
import json
import sys
from pathlib import Path

from lsm_conference.baselines import GRID
from lsm_conference.freeze import choose_budget, projected_gpu_hours
from lsm_conference.patch import CLIP, MAX_OPS

ROOT = Path(__file__).resolve().parents[1]


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def main(ledgers):
    walls = [json.loads(l)['wall_s'] for f in ledgers for l in open(f)]
    t = sum(walls) / len(walls) / 3600
    b, s = choose_budget(t)
    doc = {
        'frozen_utc': datetime.now(UTC).strftime('%Y-%m-%dT%H:%MZ'), 'budget': b, 'seeds': list(range(1, s + 1)),
        't_gpu_hours_per_evaluation': t, 't_source': {'ledgers': [str(f) for f in ledgers], 'evaluations': len(walls)},
        'projected_gpu_hours': projected_gpu_hours(b, s, t), 'gpu_hour_cap': 300, 'stop_launching_at': 290,
        'reservoir_sha256': sha('protocol/reservoir.json'), 'splits_sha256': json.loads((ROOT / 'protocol/splits.json').read_text())['sha256'],
        'prompt_sha256': sha('protocol/llm-prompt.md'),
        'llm': {'cli': 'codex', 'model': 'gpt-6-astra', 'model_reasoning_effort': 'high'},
        'unverified': {
            'lambdas': [1e-5, 1e-4, .001, .01, .1, 1., 10., 100., 1000., 10000.], 't_grid': list(GRID),
            'patch_clip': list(CLIP), 'max_ops': MAX_OPS, 'random_patch': '1 op; selector uniform; 5 % neurons or 1 % edges; mult log-uniform in clip',
            'cma': {'dims': 4, 'bounds_log2': [-1, 1], 'sigma0': 0.3, 'options': 'pycma 4.5.0 defaults'},
            'g_in_rule': 'median E rate in [5, 50] Hz on 20 fixed development recordings, per seed',
            'observation': {'factor': 4, 'channels': 2048, 'views': 4, 'view_ms': 2000, 'input_quantum_s': .001,
                            'tau_r_s': .02, 'windows': 4, 'readout': 'view-summed ridge scores, inner 4-fold lambda'},
            'reservoir': json.loads((ROOT / 'protocol/reservoir.json').read_text()),
            'b12_jitter_s': .001, 'a2_thresholds': {'gain_points': 2, 'r2_high': .5, 'subject_rise_points': 1}},
        'simulation': {'precision': 'float64', 'batch_size': 64, 'matmul_precision': 'highest'},
        'analysis_rule': ('Primary L - T, recording-level official-test accuracy averaged over seeds, hierarchical bootstrap '
                          '(subjects then seeds, n = 10000, seed 20261124, percentile 95 %). Success: estimate >= +3 points '
                          'and lower bound > 0; inconclusive: estimate >= +3 and bound <= 0; negative: estimate < +3. '
                          'LLM-specific credit also needs L > C, H, R by one-sided bootstrap p with Holm over three.'),
        'test_unlocked': False,
    }
    (ROOT / 'protocol/frozen.json').write_text(json.dumps(doc, indent=1) + '\n')
    print(json.dumps({k: doc[k] for k in ('budget', 'seeds', 't_gpu_hours_per_evaluation', 'projected_gpu_hours')}))


if __name__ == '__main__':
    main(sys.argv[1:])
