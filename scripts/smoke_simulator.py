"""B2 done-check: GPU and CPU features on 8 training recordings must agree within 1e-5; also times one batch."""
import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import jax
import numpy as np

from lsm_conference.encode import encode
from lsm_conference.reservoir import ReservoirSpec, make_reservoir
from lsm_conference.simulator import run_clips

ap = argparse.ArgumentParser()
ap.add_argument('--train-root', required=True)
ap.add_argument('--spec', required=True)
ap.add_argument('--g-in', type=float, default=1.0)
a = ap.parse_args()
paths = sorted(Path(a.train_root).rglob('*.npy'))[:8]
clips, durs, totals, secs = [], [], np.zeros(2048), 0.
for p in paths:
    _, c, d, _ = encode(np.load(p, allow_pickle=False), 4, 16, 2000, 4)
    clips += c; durs += d; totals += np.asarray(sum(c).sum(0)).ravel(); secs += sum(d) * .001
spec = replace(ReservoirSpec.from_json(a.spec), g_in=a.g_in)
graph = make_reservoir(spec, totals / secs, 1); model = spec.model()
out = dict(device=str(jax.devices('gpu')[0]), clips=len(clips), g_in=a.g_in, edges=int(np.count_nonzero(graph.w_rec)))
for precision in ('float32', 'float64'):
    res = {}
    for dev in ('gpu', 'cpu'):
        with jax.default_device(jax.devices(dev)[0]):
            run_clips(clips[:16], durs[:16], graph, model, batch_size=16, precision=precision)     # compile
            t = time.perf_counter(); f, n = run_clips(clips, durs, graph, model, batch_size=16, precision=precision)
            res[dev] = (f, n, time.perf_counter() - t)
    out[precision] = dict(max_abs_feature_diff=float(np.max(np.abs(res['gpu'][0] - res['cpu'][0]))),
                          count_mismatch=int(np.sum(res['gpu'][1] != res['cpu'][1])), gpu_s=res['gpu'][2], cpu_s=res['cpu'][2])
    rate = res['gpu'][1] / (np.array(durs)[:, None] * .001)
    out['median_e_rate_hz'] = float(np.median(rate[:, graph.excitatory].mean(0)))
out['passed'] = min(out[p]['max_abs_feature_diff'] for p in ('float32', 'float64')) <= 1e-5
print(json.dumps(out))
sys.exit(0 if out['passed'] else 1)
