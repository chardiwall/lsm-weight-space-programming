import argparse
import hashlib
import json
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from lsm_conference.check import check_diagnosis  # noqa: E402
from lsm_conference.diagnose import diagnostics, run_probes  # noqa: E402
from lsm_conference.program import (BATCH, InvalidProgram, bin_views, check_source, need, network,  # noqa: E402
                                    read_diagnosis, simulate)

SEED, CAP_S = 1, 600
CARD, PROMPT, PILOT = ROOT / 'protocol/data-card.md', ROOT / 'protocol/llm-prompt-c.md', ROOT / 'protocol/pilot-c.json'
STARTS = {'M': ('maass', 'Maass, Natschlaeger & Markram 2002 reconstruction: current-based LIF, distance-dependent '
                         'E/I connectivity'),
          'W': ('wijesinghe', 'Wijesinghe et al. 2019 adaptation: conductance LIF, two 0.5 ms substeps inside each '
                              '1 ms step')}
SHOWN = ('turn', 'diagnosis', 'status', 'error', 'accuracy', 'kept', 'predicted_effect_held')


def sha(b):
    return hashlib.sha256(b).hexdigest()


def prompt(arm, turn, budget, incumbent, cap_s, seed=SEED):
    parts = dict(re.findall(r'=== (\w+) ===\n(.*?)(?=\n=== |\Z)', PROMPT.read_text(), re.S))
    key = 'rewrite' if turn else 'S0' if arm == 'S' else 'start0'
    f = {'arm': arm, 'turn': turn, 'budget': budget, 'remaining': budget - turn, 'seed': seed, 'cap_s': cap_s,
         'incumbent': 'none yet' if incumbent is None else f'{incumbent:.4f}', 'paper': STARTS.get(arm, ('', ''))[1]}
    return parts['common'].format(situation=parts[key].format(**f), **f)


def flatten(d, prefix=''):
    if isinstance(d, (dict, list)):
        out = {}
        for k, v in (d.items() if isinstance(d, dict) else enumerate(d)):
            out |= flatten(v, f'{prefix}.{k}' if prefix else str(k))
        return out
    return {prefix: d} if isinstance(d, (int, float)) and not isinstance(d, bool) else {}


def held(effect, before, after, noise):
    a, b = flatten(before).get(effect['metric']), flatten(after).get(effect['metric'])
    if a is None or b is None:
        return None
    change = (b - a) * (1 if effect['direction'] == 'up' else -1)
    return bool(change > max(effect['min_change'], noise.get(effect['metric'], 0.)))


def pilot_data(train_root, pilot):
    paths = json.loads(Path(pilot).read_text())['recordings']
    raws = [np.load(Path(train_root) / p, allow_pickle=False) for p in paths]
    return raws, np.array([int(Path(p).stem) for p in paths]), np.array([p.split('_')[0] for p in paths])


def score(src, seed, train_root, pilot, cap_s, start=None):
    t0 = time.monotonic(); left = lambda: cap_s - (time.monotonic() - t0)
    net = network(src, seed)
    if start is not None:
        ref = network(start, seed)
        same = net.keys() == ref.keys() and all(
            np.array_equal(net[k], ref[k]) if isinstance(ref[k], np.ndarray) else net[k] == ref[k]
            for k in ref if k not in ('w_out', 'b_out', 'hash'))
        need(same, 'turn 0 may change only w_out and b_out of the start network')
    raws, labels, subjects = pilot_data(train_root, pilot); ro = net['readout']
    clips = [c for r in raws for c in bin_views(r, net['pool'], net['dt'], ro['view_ms'], ro['views'])]
    out = simulate(src, seed, net, clips, timeout_s=left())
    again = simulate(src, seed, net, clips[:BATCH], timeout_s=left())
    need(all(np.array_equal(again[k], out[k][:BATCH]) for k in again), 'same seed gave different outputs')
    if start is not None:
        need(np.array_equal(simulate(start, seed, ref, clips[:2], timeout_s=left())['binned'], out['binned'][:2]),
             'turn 0 may change only w_out and b_out of the start network')
    probe = run_probes(src, seed, net, clips, labels, timeout_s=left())
    return net, diagnostics(net, out, labels, subjects, probe), float(out['counts'].sum())


def incumbent(arm_dir):
    p = arm_dir / 'incumbent'
    if not (p / 'diagnostics.json').exists():
        return None
    return json.loads((p / 'result.json').read_text())['accuracy'], json.loads((p / 'diagnostics.json').read_text())


def save(out, src, diag, net, row):
    shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)
    if src is not None:
        (out / 'program.py').write_text(src)
    if diag is not None:
        (out / 'diagnostics.json').write_text(json.dumps(diag, indent=1))
        edges = np.argwhere(net['w_rec'] != 0)
        np.savez(out / 'graph.npz', w_rec=net['w_rec'], edges=edges, mult=np.ones(len(edges)),
                 excitatory=net['excitatory'], positions=net['positions'], w_in_sum=net['w_in'].sum(1))
    (out / 'result.json').write_text(json.dumps(row, indent=1, default=float))
    with open(out.parent / 'ledger.jsonl', 'a') as f:
        f.write(json.dumps(row, default=float) + '\n')


def run_candidate(a, src, seed, start, kind):
    row = {'arm': a.arm, 'seed': seed, 'turn': a.turn, 'kind': kind, 'program_sha256': src and sha(src.encode()),
           'data_card_sha256': sha(CARD.read_bytes()), 'diagnosis': None}
    for name in ('prompt.md', 'launch.json'):
        p = Path(a.work) / name
        row[name.split('.')[0]] = (sha(p.read_bytes()) if name == 'prompt.md' else json.loads(p.read_text())) \
            if p.exists() else None
    t0, diag, net = time.monotonic(), None, None
    try:
        need(src is not None, 'program.py missing')
        check_source(src); row['diagnosis'] = read_diagnosis(src)
        if a.turn and kind == 'turn':
            check_diagnosis(row['diagnosis'])
        net, diag, spikes = score(src, seed, a.train_root, a.pilot, a.cap_s, start)
        perf = diag['performance']
        row |= {'status': 'ok' if spikes else 'silent', 'error': None, 'weight_sha256': net['hash'],
                'accuracy': perf['accuracy'], 'per_class_recall': perf['per_class_recall'],
                'mean_rate_hz': diag['activity_health']['mean_rate_hz']}
    except (InvalidProgram, ValueError) as e:
        row |= {'status': 'invalid', 'error': str(e)[:2000], 'accuracy': None}
    row['wall_s'] = time.monotonic() - t0
    return row, diag, net


def evaluate(a):
    arm_dir, work = Path(a.run) / a.arm, Path(a.work)
    src = (work / 'program.py').read_text() if (work / 'program.py').exists() else None
    start_path = work / 'start/program.py'
    start = start_path.read_text() if a.turn == 0 and start_path.exists() else None
    inc = incumbent(arm_dir)
    row, diag, net = run_candidate(a, src, a.seed, start, 'turn')
    row['kept'] = diag is not None and (inc is None or row['accuracy'] > inc[0])
    noise = Path(a.run) / 'noise.json'
    row['noise_floor'] = noise.exists()
    row['predicted_effect_held'] = held(row['diagnosis']['predicted_effect'], inc[1], diag, json.loads(
        noise.read_text()) if noise.exists() else {}) if diag is not None and inc and a.turn else None
    out = arm_dir / f'turn-{a.turn:03d}'
    save(out, src, diag, net, row)
    for name in ('last', 'incumbent') if row['kept'] else ('last',):
        shutil.rmtree(arm_dir / name, ignore_errors=True); shutil.copytree(out, arm_dir / name)
    print(json.dumps({k: row.get(k) for k in ('arm', 'turn', 'status', 'error', 'accuracy', 'kept', 'wall_s')}))


def noise(a):
    base = Path(a.run) / a.arm / 'turn-000'
    row, diag, net = run_candidate(a, (base / 'program.py').read_text(), a.seed + 1, None, 'noise')
    need(diag is not None, f'noise-floor run invalid: {row["error"]}')
    before = flatten(json.loads((base / 'diagnostics.json').read_text())); after = flatten(diag)
    floor = {k: abs(after[k] - before[k]) for k in before.keys() & after.keys()}
    (Path(a.run) / 'noise.json').write_text(json.dumps(dict(sorted(floor.items())), indent=1))
    row['kept'] = False
    save(Path(a.run) / a.arm / 'noise', None, diag, net, row)


def confirm(a):
    arm_dir = Path(a.run) / a.arm
    if (arm_dir / 'confirm').exists():
        sys.exit('confirmation set already scored')
    inc = json.loads((arm_dir / 'incumbent/result.json').read_text())
    a.turn = inc['turn']
    row, diag, net = run_candidate(a, (arm_dir / 'incumbent/program.py').read_text(), inc['seed'], None, 'confirm')
    row['kept'] = False
    save(arm_dir / 'confirm', None, diag, net, row)
    print(json.dumps({k: row.get(k) for k in ('arm', 'seed', 'turn', 'status', 'accuracy', 'wall_s')}))


def prepare(a):
    arm_dir, work = Path(a.run) / a.arm, Path(a.work)
    shutil.rmtree(work, ignore_errors=True); work.mkdir(parents=True)
    shutil.copyfile(CARD, work / 'data-card.md')
    inc = incumbent(arm_dir)
    (work / 'prompt.md').write_text(prompt(a.arm, a.turn, a.budget, inc and inc[0], a.cap_s, a.seed))
    if a.turn == 0 and a.arm in STARTS:
        (work / 'start').mkdir(); shutil.copyfile(Path(a.starts) / f'{STARTS[a.arm][0]}.py', work / 'start/program.py')
    for name in ('incumbent', 'last'):
        if a.turn and (arm_dir / name).exists():
            shutil.copytree(arm_dir / name, work / name)
    rows = [json.loads(x) for x in (arm_dir / 'ledger.jsonl').read_text().splitlines()] \
        if (arm_dir / 'ledger.jsonl').exists() else []
    (work / 'ledger.jsonl').write_text(''.join(json.dumps({k: r.get(k) for k in SHOWN}) + '\n'
                                               for r in rows if r['kind'] == 'turn'))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=['prepare', 'evaluate', 'noise', 'confirm'])
    ap.add_argument('--run', required=True); ap.add_argument('--arm', choices=['S', 'M', 'W'], default='M')
    ap.add_argument('--turn', type=int, default=0); ap.add_argument('--work', default='.')
    ap.add_argument('--budget', type=int, default=1); ap.add_argument('--starts')
    ap.add_argument('--train-root'); ap.add_argument('--pilot', default=str(PILOT))
    ap.add_argument('--cap-s', type=float, default=CAP_S); ap.add_argument('--seed', type=int, default=SEED)
    a = ap.parse_args(argv)
    {'prepare': prepare, 'evaluate': evaluate, 'noise': noise, 'confirm': confirm}[a.action](a)


if __name__ == '__main__':
    main()
