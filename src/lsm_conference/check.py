import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from .program import InvalidProgram, need, network, read_diagnosis, simulate

EVENTS_PER_MS, RECORDINGS = 40, 220


def check_diagnosis(d):
    need(isinstance(d, dict) and all(isinstance(d.get(k), str) and d[k] for k in
                                     ('observation', 'component', 'intervention')),
         'DIAGNOSIS needs nonempty strings observation, component, intervention')
    e = d.get('predicted_effect')
    need(isinstance(e, dict) and isinstance(e.get('metric'), str) and e.get('direction') in ('up', 'down')
         and isinstance(e.get('min_change'), (int, float)) and e['min_change'] >= 0,
         'predicted_effect needs metric (str), direction ("up" or "down"), min_change (number >= 0)')


def synthetic(net, views, seed=0):
    rng = np.random.default_rng(seed)
    c = 2 * (128 // net['pool']) ** 2
    steps = round(net['readout']['view_ms'] * 1000) // round(net['dt'] * 1e6)
    n = rng.poisson(EVENTS_PER_MS * net['dt'] / .001 * steps, views)
    return [csr_matrix((np.ones(k, np.float32), (rng.integers(0, steps, k), rng.integers(0, c, k))), shape=(steps, c))
            for k in n]


def run(src, diagnosis_required=False):
    if diagnosis_required:
        check_diagnosis(read_diagnosis(src))
    net = network(src, 0); clips = synthetic(net, 2)
    t = time.perf_counter(); a = simulate(src, 0, net, clips); per_view = (time.perf_counter() - t) / len(clips)
    b = simulate(src, 0, net, clips)
    need(all(np.array_equal(a[k], b[k]) for k in a), 'same seed gave different outputs')
    seconds = net['readout']['view_ms'] / 1000 * len(clips)
    rates = [a['counts'][:, net['population'] == i].sum() / (seconds * max(1, (net['population'] == i).sum()))
             for i in range(len(net['populations']))]
    return [f'weight sha256 {net["hash"]}', f'dt {net["dt"]} s, pool {net["pool"]}, readout {net["readout"]}',
            'synthetic rate (Hz) per population: ' + ', '.join(
                f'{p.get("name", i)} {r:.2f}' for i, (p, r) in enumerate(zip(net['populations'], rates))),
            f'silent fraction {np.mean(a["counts"].sum(0) == 0):.3f}',
            f'seconds per view {per_view:.2f}; estimated seconds for {RECORDINGS} recordings x '
            f'{net["readout"]["views"]} views: {per_view * RECORDINGS * net["readout"]["views"]:.0f}']


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python3 -m lsm_conference.check')
    ap.add_argument('program'); ap.add_argument('--diagnosis', action='store_true')
    a = ap.parse_args(argv)
    try:
        lines = run(Path(a.program).read_text(), a.diagnosis)
    except InvalidProgram as e:
        print(f'invalid: {e}'); return 1
    print('ok\n' + '\n'.join(lines)); return 0


if __name__ == '__main__':
    sys.exit(main())
