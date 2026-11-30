import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from lsm_conference.splits import SEED, development_records  # noqa: E402

PER_CLASS, BIN_S, WIDTH, HEADING = 20, .05, 32, '## Statistics (L1)\n'


def pilot_document(records, per_class=PER_CLASS):
    rng = np.random.default_rng(SEED)
    labels = np.array([r['label'] for r in records])
    pick = sorted(int(i) for c in range(11) for i in rng.choice(np.flatnonzero(labels == c), per_class, replace=False))
    body = {'seed': SEED, 'per_class': per_class, 'recordings': [records[i]['path'] for i in pick]}
    return body | {'sha256': hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()}


def l1_stats(raws):
    durations, counts, on, sums, seen = [], [], 0, np.zeros(0), np.zeros(0)
    occupancy = np.zeros((2, WIDTH, WIDTH))
    for r in raws:
        t = r[:, 3] - r[0, 3]; p = r[:, 2].astype(int)
        durations.append((t[-1] + 1) / 1000); counts.append(len(r)); on += int(p.sum())
        np.add.at(occupancy, (p, r[:, 1].astype(int) // 4, r[:, 0].astype(int) // 4), 1)
        bins = np.bincount((t // (1000 * BIN_S)).astype(int))
        if len(bins) > len(sums):
            sums, seen = np.pad(sums, (0, len(bins) - len(sums))), np.pad(seen, (0, len(bins) - len(seen)))
        sums[:len(bins)] += bins; seen[:len(bins)] += 1
    d = np.array(durations); n = np.array(counts)
    keep = int(np.ceil(np.median(d) / BIN_S))
    total = occupancy.sum((1, 2), keepdims=True)
    return {'recordings': len(d), 'duration_s': [float(d.min()), float(np.median(d)), float(d.max())],
            'events_per_recording': [int(n.min()), float(np.median(n)), int(n.max())],
            'events_per_second_median': float(np.median(n / d)), 'on_fraction': on / n.sum(),
            'rate_50ms_hz': np.rint(sums[:keep] / seen[:keep] / BIN_S).astype(int).tolist(),
            'occupancy_permille': np.rint(1000 * occupancy / np.maximum(total, 1)).astype(int).tolist()}


def render_card(card, s):
    lines = [f'Computed from {s["recordings"]} development recordings that are not in the pilot set. '
             'They are pooled over classes and carry no label information.', '',
             f'- Duration (s): min {s["duration_s"][0]:.3f}, median {s["duration_s"][1]:.3f}, '
             f'max {s["duration_s"][2]:.3f}',
             f'- Events per recording: min {s["events_per_recording"][0]}, median {s["events_per_recording"][1]:g}, '
             f'max {s["events_per_recording"][2]}',
             f'- Events per second (median over recordings): {s["events_per_second_median"]:.0f}',
             f'- ON fraction (all events): {s["on_fraction"]:.4f}', '',
             'Event rate over time (events per second, mean over recordings still running, 50 ms bins from the '
             'first event, up to the median duration):', '', ' '.join(map(str, s['rate_50ms_hz'])), '']
    for p, name in ((1, 'ON'), (0, 'OFF')):
        lines += [f'Occupancy, {name} events, per mille of all {name} events; row y = 0..31 (top line y = 0), '
                  'column x = 0..31 (4 x 4 pooled pixels):', '', '```']
        lines += [' '.join(f'{v:3d}' for v in row) for row in s['occupancy_permille'][p]] + ['```', '']
    return card[:card.index(HEADING) + len(HEADING)] + '\n'.join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-root', required=True)
    a = ap.parse_args(argv)
    records = development_records(a.train_root)
    doc = pilot_document(records)
    (ROOT / 'protocol/pilot-c.json').write_text(json.dumps(doc, indent=1) + '\n')
    rest = [r['path'] for r in records if r['path'] not in set(doc['recordings'])]
    stats = l1_stats(np.load(Path(a.train_root) / p, allow_pickle=False) for p in rest)
    card = ROOT / 'protocol/data-card.md'
    card.write_text(render_card(card.read_text(), stats))
    print(f'pilot {len(doc["recordings"])} recordings sha256 {doc["sha256"]}; statistics from {len(rest)}; '
          f'card sha256 {hashlib.sha256(card.read_bytes()).hexdigest()}')


if __name__ == '__main__':
    main()
