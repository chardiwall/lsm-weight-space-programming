"""Encode the development release once and cache it (one npz per node).

Rows follow lsm_conference.splits.development_records (sorted paths). Each recording gives `views` clips
(encode settings: factor 4 -> 2,048 channels, 16 frame windows, 2,000 ms views, 4 views; pilot, UNVERIFIED).
Input rates r_j = delivered view counts / view seconds over all development recordings (design Eq. 7);
label-free, shared by every fold because one reservoir per seed serves all folds.
"""
import numpy as np
from scipy.sparse import csr_matrix

from .encode import encode
from .evaluate import DevData
from .splits import development_records

FACTOR, FRAME_WINDOWS, CLIP_MS, VIEWS = 4, 16, 2000, 4


def build_dev(train_root):
    clips, durs, labels, subjects = [], [], [], []
    for r in development_records(train_root):
        _, c, d, _ = encode(np.load(f'{train_root}/{r["path"]}', allow_pickle=False), FACTOR, FRAME_WINDOWS, CLIP_MS, VIEWS)
        clips += c; durs += [float(x) for x in d]; labels.append(r['label']); subjects.append(r['subject'])
    data = DevData(clips, durs, np.array(labels), np.array(subjects), VIEWS)
    total = sum(np.asarray(c.sum(0)).ravel() for c in clips)
    return data, total / (np.sum(durs) * .001)


def save_dev(path, data, rates):
    nnz = [c.nnz for c in data.clips]
    np.savez(path, indptr=np.stack([c.indptr for c in data.clips]), indices=np.concatenate([c.indices for c in data.clips]),
             values=np.concatenate([c.data for c in data.clips]), nnz=np.array(nnz), shape=np.array(data.clips[0].shape),
             durations_ms=np.array(data.durations_ms), labels=data.labels, subjects=data.subjects, views=data.views,
             rates=rates)


def load_dev(path):
    z = dict(np.load(path))  # materialise once: indexing an NpzFile re-reads the whole member on every access
    shape = tuple(z['shape']); values, indices = z['values'], z['indices']
    ends = np.cumsum(z['nnz']); starts = ends - z['nnz']
    clips = [csr_matrix((values[a:b], indices[a:b], p), shape=shape) for a, b, p in zip(starts, ends, z['indptr'])]
    data = DevData(clips, z['durations_ms'].tolist(), z['labels'], z['subjects'], int(z['views']))
    return data, z['rates']
