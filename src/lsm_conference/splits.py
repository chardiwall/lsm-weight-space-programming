"""Development folds over the DVS Gesture training release and the sealed official test (B3).

Development = every ibmGestureTrain recording (expected 1,077 recordings, 23 subjects); 5 subject-grouped folds,
seed 20261124, every class in every fold (lsm_conference.folds.group_folds). Only file names are listed here.
The official test (ibmGestureTest) may be read only when tag freeze-v1 is HEAD or an ancestor of HEAD (the unlock
commit necessarily follows the tag) and protocol/frozen.json has "test_unlocked": true. In a cluster snapshot, which
has no .git, this comes from the GIT_TAGS file that slurm/snapshot.sh writes and SHA256SUMS covers.
"""
import hashlib
import json
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

from .folds import group_folds

SEED, FOLDS = 20261124, 5


def development_records(train_root):
    out = []
    for p in sorted(Path(train_root).rglob('*.npy')):
        m = re.fullmatch(r'(user\d+)_.+', p.parent.name)
        if m is None:
            raise ValueError(f'subject identity missing: {p}')
        out.append({'path': f'{p.parent.name}/{p.name}', 'subject': m[1], 'label': int(p.stem)})
    return out


def dev_folds(records):
    samples = [SimpleNamespace(sample_id=r['path'], group_id=r['subject'], label=r['label'], split='train')
               for r in records]
    return group_folds(samples, FOLDS, SEED)


def splits_document(records):
    folds = dev_folds(records)
    fold_of = {records[i]['subject']: f for f, (_, va) in enumerate(folds) for i in va}
    body = {'seed': SEED, 'folds': FOLDS, 'recordings': [r['path'] for r in records],
            'fold_of_subject': dict(sorted(fold_of.items()))}
    blob = json.dumps(body, sort_keys=True).encode()
    return body | {'sha256': hashlib.sha256(blob).hexdigest()}


def _frozen(repo):
    tags = Path(repo) / 'GIT_TAGS'
    if tags.exists():
        return 'freeze-v1' in tags.read_text().split()
    r = subprocess.run(['git', '-C', str(repo), 'merge-base', '--is-ancestor', 'freeze-v1', 'HEAD'], capture_output=True)
    return r.returncode == 0


def load_test_release(dvs_root, repo):
    """Return the test recording paths, only after the freeze; raises RuntimeError otherwise."""
    frozen = Path(repo) / 'protocol/frozen.json'
    unlocked = frozen.exists() and json.loads(frozen.read_text()).get('test_unlocked') is True
    if not (unlocked and _frozen(repo)):
        raise RuntimeError('test release sealed')
    return sorted((Path(dvs_root) / 'DVSGesture/ibmGestureTest').rglob('*.npy'))
