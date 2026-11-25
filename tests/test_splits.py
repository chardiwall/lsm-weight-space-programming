import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from lsm_conference import splits


def fake_tree(root, subjects=12):
    for s in range(1, subjects + 1):
        for light in ('led', 'natural'):
            d = root / f'user{s:02d}_{light}'; d.mkdir(parents=True)
            for c in range(11):
                (d / f'{c}.npy').write_bytes(b'')
    return root


def test_test_release_sealed(tmp_path):
    with pytest.raises(RuntimeError, match='test release sealed'):
        splits.load_test_release(tmp_path, Path(__file__).parents[1])


def test_folds_disjoint_cover_and_have_all_classes(tmp_path):
    recs = splits.development_records(fake_tree(tmp_path / 'ibmGestureTrain'))
    folds = splits.dev_folds(recs)
    assert sorted(np.concatenate([va for _, va in folds]).tolist()) == list(range(len(recs)))
    subj = np.array([r['subject'] for r in recs]); lab = np.array([r['label'] for r in recs])
    for tr, va in folds:
        assert not set(subj[tr]) & set(subj[va])
        assert len(set(lab[va])) == 11 and len(set(lab[tr])) == 11


def test_splits_json_hash_is_stable(tmp_path):
    root = fake_tree(tmp_path / 'ibmGestureTrain')
    a = splits.splits_document(splits.development_records(root))
    b = splits.splits_document(splits.development_records(root))
    assert a['sha256'] == b['sha256'] and len(a['sha256']) == 64
    assert set(a['fold_of_subject']) == {f'user{s:02d}' for s in range(1, 13)}


def test_unlock_needs_freeze_tag_in_history_and_flag(tmp_path):
    repo = tmp_path / 'repo'; (repo / 'protocol').mkdir(parents=True)
    (repo / 'protocol/frozen.json').write_text(json.dumps({'test_unlocked': True}))
    (repo / 'GIT_TAGS').write_text('')
    with pytest.raises(RuntimeError, match='test release sealed'):
        splits.load_test_release(tmp_path, repo)
    (repo / 'GIT_TAGS').write_text(' freeze-v1')
    (repo / 'protocol/freeze-v1.json').write_text(json.dumps({'test_unlocked': False}))
    names = ('GIT_TAGS', 'protocol/frozen.json', 'protocol/freeze-v1.json')
    (repo / 'SHA256SUMS').write_text(''.join(
        f'{hashlib.sha256((repo / p).read_bytes()).hexdigest()}  ./{p}\n' for p in names))
    (tmp_path / 'DVSGesture/ibmGestureTest/user24_led').mkdir(parents=True)
    assert splits.load_test_release(tmp_path, repo) == []


def test_tag_marker_alone_cannot_unlock_a_snapshot(tmp_path):
    repo = tmp_path / 'repo'
    (repo / 'protocol').mkdir(parents=True)
    (repo / 'protocol/frozen.json').write_text(json.dumps({'test_unlocked': True, 'budget': 50}))
    (repo / 'GIT_TAGS').write_text('freeze-v1')
    with pytest.raises(RuntimeError, match='test release sealed'):
        splits.load_test_release(tmp_path, repo)
