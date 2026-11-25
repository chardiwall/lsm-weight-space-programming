"""Run one arm for one seed on development data (B5, B6, B9). Outputs under $RUN_ROOT/<seed>/<arm>/.

  O      one evaluation of the calibrated original reservoir
  T      5 x 5 global input x recurrent gain grid; writes T/selected.json (a, b)
  C R H  B evaluations from T over the shared patch space; writes <arm>/selected.json and selected_cum.npy
  input  input-only readouts: {count, log1p} x windows {1, 4, 8, 16}, plus PCA to 500 dimensions of the best
g_in is calibrated once per seed on 20 fixed development recordings and stored in <seed>/calibration.json.
"""
import argparse
import fcntl
import json
import os
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from lsm_conference.baselines import calibrate_g_in, input_features, pick_t, scaled, t_grid
from lsm_conference.devdata import build_dev, load_dev, save_dev
from lsm_conference.evaluate import evaluate, fit_readout, readout_cv
from lsm_conference.inspect import save_inspection_graph
from lsm_conference.patch import patched_graph
from lsm_conference.reservoir import ReservoirSpec, edge_table, make_reservoir, positions_and_types
from lsm_conference.search import Ledger, run_class_cma, run_hill, run_patch_arm, run_random
from lsm_conference.simulator import run_clips
from lsm_conference.splits import SEED, dev_folds, development_records, splits_document

LAMBDAS = [1e-5, 1e-4, .001, .01, .1, 1., 10., 100., 1000., 10000.]  # pilot harness.LAMBDAS (UNVERIFIED)
ARM_SEED = {'C': 1, 'R': 2, 'H': 3}
PRECISION = 'float64'  # B2 smoke 4782: GPU = CPU to 2.7e-15, same GPU time as float32 (1.14 s / 32 clips)
CALIBRATION_RECORDINGS = 20  # B1 rule


def dev(local, train_root):
    path = Path(local) / 'dev.npz'
    with open(Path(local) / 'dev.lock', 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            data, rates = build_dev(train_root); save_dev(str(path) + '.tmp.npz', data, rates)
            Path(str(path) + '.tmp.npz').rename(path)
    return load_dev(path)


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float))


def calibrated_spec(spec, data, rates, seed, out):
    path = out / 'calibration.json'
    if path.exists():
        return replace(spec, g_in=json.loads(path.read_text())['g_in'])
    pick = np.random.default_rng(SEED).permutation(len(data.labels))[:CALIBRATION_RECORDINGS]
    clips = [data.clips[r * data.views + v] for r in pick for v in range(data.views)]
    durs = [data.durations_ms[r * data.views + v] for r in pick for v in range(data.views)]
    model = spec.model(); t = time.perf_counter()

    def measure(g):
        _, counts = run_clips(clips, durs, g, model, batch_size=40, precision=PRECISION)
        rate = counts.sum(0) / (np.sum(durs) * .001)
        return float(np.median(rate[g.excitatory]))
    g, hist = calibrate_g_in(lambda x: make_reservoir(replace(spec, g_in=x), rates, seed), measure, 5., 50.)
    write(path, {'g_in': g, 'history': hist, 'recordings': pick.tolist(), 'gpu_s': time.perf_counter() - t,
                 'rule': 'median E rate in [5, 50] Hz on 20 fixed development recordings (UNVERIFIED)'})
    return replace(spec, g_in=g)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True, choices=['O', 'T', 'C', 'R', 'H', 'L', 'input'])
    ap.add_argument('--llm-timeout-s', type=float, default=13 * 3600)  # > run_llm_arm.sh's 12 h usage-limit wait
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--budget', type=int, default=50)
    ap.add_argument('--run-root', required=True)
    ap.add_argument('--local', required=True)
    ap.add_argument('--train-root', required=True)
    ap.add_argument('--spec', default='protocol/reservoir.json')
    ap.add_argument('--splits', default='protocol/splits.json')
    ap.add_argument('--resume', action='store_true', help='L only: replay the existing ledger and continue (node failure)')
    a = ap.parse_args(argv)
    split = json.loads(Path(a.splits).read_text())
    records = development_records(a.train_root)
    if ([r['path'] for r in records] != split['recordings']
            or splits_document(records)['sha256'] != split['sha256']):
        raise ValueError('development listing differs from protocol/splits.json')
    data, rates = dev(a.local, a.train_root)
    if (data.subjects.tolist() != [r['subject'] for r in records]
            or data.labels.tolist() != [r['label'] for r in records]):
        raise ValueError('cached development rows differ from protocol/splits.json')
    folds = dev_folds([{'path': str(i), 'subject': r['subject'], 'label': r['label']}
                       for i, r in enumerate(records)])
    out = Path(a.run_root) / str(a.seed); arm_dir = out / a.arm; arm_dir.mkdir(parents=True, exist_ok=True)
    cache = Path(a.local) / 'features'
    spec = ReservoirSpec.from_json(a.spec)
    if a.arm == 'input':
        return run_input(data, folds, arm_dir)
    spec = calibrated_spec(spec, data, rates, a.seed, out); model = spec.model()
    o = make_reservoir(spec, rates, a.seed)
    led = Ledger(arm_dir / 'ledger.jsonl', a.arm, a.seed)
    score = lambda g: evaluate(g, model, data, folds, LAMBDAS, precision=PRECISION, cache_dir=cache)
    if a.arm == 'O':
        ev = score(o); led.append(index=0, patch=None, **{k: v for k, v in asdict(ev).items() if k != 'predictions'})
        write(arm_dir / 'selected.json', {'index': 0, 'cv_accuracy': ev.cv_accuracy, 'predictions': ev.predictions})
        return
    if a.arm == 'T':
        res = []
        for i, (x, y) in enumerate(t_grid()):
            ev = score(scaled(o, x, y)); res.append(((x, y), ev.cv_accuracy))
            led.append(index=i, params={'w_in': x, 'w_rec': y}, **{k: v for k, v in asdict(ev).items() if k != 'predictions'})
        x, y = pick_t(res)
        write(arm_dir / 'selected.json', {'w_in': x, 'w_rec': y, 'cv_accuracy': dict(res)[(x, y)], 'rule': 'ties nearest (1,1)'})
        return
    t = json.loads((out / 'T/selected.json').read_text()); tg = scaled(o, t['w_in'], t['w_rec']); edges = edge_table(tg)
    patched = lambda cum: score(patched_graph(tg, edges, cum))
    if a.arm == 'L':
        pos = positions_and_types(spec)[0]
        propose = llm_proposer(arm_dir, led, tg, edges, pos, a.budget, t['cv_accuracy'], a.llm_timeout_s)
        done = [json.loads(l) for l in open(led.path)] if a.resume else ()
        best = run_patch_arm(propose, True, a.budget, patched, led, edges, tg.excitatory, t['cv_accuracy'], done=done)
        np.save(arm_dir / 'selected_cum.npy', best.pop('cum'))
        write(arm_dir / 'selected.json', best | {'budget': a.budget, 'start': 'T', 'start_cv_accuracy': t['cv_accuracy']})
        return
    rng = np.random.default_rng([a.seed, ARM_SEED[a.arm]])
    run = {'C': lambda: run_class_cma(a.seed, a.budget, patched, led, edges, tg.excitatory, t['cv_accuracy']),
           'R': lambda: run_random(rng, a.budget, patched, led, edges, tg.excitatory, t['cv_accuracy']),
           'H': lambda: run_hill(rng, a.budget, patched, led, edges, tg.excitatory, t['cv_accuracy'])}[a.arm]
    best = run()
    np.save(arm_dir / 'selected_cum.npy', best.pop('cum'))
    write(arm_dir / 'selected.json', best | {'budget': a.budget, 'start': 'T', 'start_cv_accuracy': t['cv_accuracy']})


def llm_proposer(arm_dir, ledger, tg, edges, positions, budget, start_cv, timeout_s):
    """Publish turn inputs under work/turn-NNN/ and wait for patch.json (or nopatch) from scripts/run_llm_arm.sh."""
    prompt = Path('protocol/llm-prompt.md').read_text()

    def propose(i, cum, history):
        d = arm_dir / 'work' / f'turn-{i:03d}'; d.mkdir(parents=True, exist_ok=True)
        accs = [acc for _, acc in history if acc is not None]
        inc = max([start_cv] + accs)
        save_inspection_graph(d / 'graph.npz', tg, edges, cum, positions)
        (d / 'ledger.jsonl').write_text(ledger.path.read_text() if ledger.path.exists() else '')
        (d / 'PROMPT.md').write_text(prompt.format(index=i + 1, budget=budget, remaining=budget - i,
                                                   incumbent_cv=inc, start_cv=start_cv))
        (d / 'request').write_text(str(time.time()))
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            names = os.listdir(d)  # readdir revalidates; stat() can serve a stale negative NFS lookup for minutes
            if 'patch.json' in names:
                return json.loads((d / 'patch.json').read_text())
            if 'nopatch' in names:
                raise RuntimeError('LLM turn wrote no patch.json')
            time.sleep(10)
        raise TimeoutError('no LLM response before the turn deadline')
    return propose


def run_input(data, folds, arm_dir):
    rows, best = [], None
    for transform in ('count', 'log1p'):
        for w in (1, 4, 8, 16):
            x = input_features(data.clips, data.views, w, transform)
            pred = readout_cv(x, data.labels, data.subjects, folds, LAMBDAS)
            acc = float(np.mean(pred == data.labels)); rows.append({'transform': transform, 'windows': w, 'cv_accuracy': acc})
            if best is None or acc > best[0]:
                best = (acc, transform, w, x)
    acc, transform, w, x = best
    pred = np.full(len(data.labels), -1)
    for tr, va in folds:   # PCA to 500 dims, fitted on the fitting recordings' views only
        flat = x[tr].reshape(-1, x.shape[2]); mu = flat.mean(0)
        _, _, vt = np.linalg.svd(flat - mu, full_matrices=False); basis = vt[:500].T
        proj = lambda r: ((x[r] - mu) @ basis)
        z = np.zeros((len(data.labels), x.shape[1], basis.shape[1])); z[tr] = proj(tr); z[va] = proj(va)
        mu2, sd, wr, b, _ = fit_readout(z, data.labels, data.subjects, tr, LAMBDAS)
        pred[va] = (np.einsum('rvd,dk->rk', (z[va] - mu2) / sd, wr) + x.shape[1] * b).argmax(1)
    rows.append({'transform': transform, 'windows': w, 'pca': 500, 'cv_accuracy': float(np.mean(pred == data.labels))})
    for r in rows:
        Ledger(arm_dir / 'ledger.jsonl', 'input', 0).append(**r, status='ok')
    write(arm_dir / 'selected.json', {'transform': transform, 'windows': w, 'cv_accuracy': acc, 'rows': rows})


if __name__ == '__main__':
    main()
