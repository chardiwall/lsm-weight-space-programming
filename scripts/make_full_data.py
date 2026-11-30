import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from lsm_conference.splits import SEED, development_records  # noqa: E402

CONFIRM_SUBJECTS = 4


def confirm_document(records, n=CONFIRM_SUBJECTS):
    subjects = sorted({r['subject'] for r in records})
    chosen = sorted(str(s) for s in np.random.default_rng(SEED).choice(subjects, n, replace=False))
    body = {'seed': SEED, 'subjects': chosen,
            'recordings': sorted(r['path'] for r in records if r['subject'] in chosen)}
    return body | {'sha256': hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()}


def scored_document(records, confirm):
    held_out = set(confirm['recordings'])
    body = {'confirm_sha256': confirm['sha256'],
            'recordings': sorted(r['path'] for r in records if r['path'] not in held_out)}
    return body | {'sha256': hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-root', required=True)
    a = ap.parse_args(argv)
    records = development_records(a.train_root)
    doc = confirm_document(records)
    (ROOT / 'protocol/confirm-c.json').write_text(json.dumps(doc, indent=1) + '\n')
    scored = scored_document(records, doc)
    (ROOT / 'protocol/scored-c.json').write_text(json.dumps(scored, indent=1) + '\n')
    print(f'confirmation subjects {doc["subjects"]}: {len(doc["recordings"])} recordings, '
          f'{len(scored["recordings"])} scored; sha256 {doc["sha256"]}, scored {scored["sha256"]}')


if __name__ == '__main__':
    main()
