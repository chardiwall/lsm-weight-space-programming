import numpy as np
from lsm_conference.devdata import build_dev, load_dev, save_dev


def write_tree(root):
    rng = np.random.default_rng(0)
    for s in (1, 2):
        d = root / f'user{s:02d}_led'; d.mkdir(parents=True)
        for c in range(3):
            t = np.sort(rng.uniform(0, 5000, 400)); xy = rng.integers(0, 128, (400, 2))
            np.save(d / f'{c}.npy', np.column_stack([xy, rng.integers(0, 2, 400), t]))
    return root


def test_roundtrip_preserves_clips_and_rates(tmp_path):
    root = write_tree(tmp_path / 'ibmGestureTrain')
    data, rates = build_dev(root)
    assert len(data.clips) == 6 * 4 and data.views == 4 and data.labels.tolist() == [0, 1, 2, 0, 1, 2]
    assert data.subjects.tolist() == ['user01'] * 3 + ['user02'] * 3
    save_dev(tmp_path / 'dev.npz', data, rates)
    back, r2 = load_dev(tmp_path / 'dev.npz')
    np.testing.assert_array_equal(rates, r2)
    for a, b in zip(data.clips, back.clips):
        assert (a != b).nnz == 0
    assert back.durations_ms == data.durations_ms
    # rates = delivered counts / view seconds over all recordings (label-free, Hz)
    total = sum(np.asarray(c.sum(0)).ravel() for c in data.clips)
    np.testing.assert_allclose(rates, total / (np.sum(data.durations_ms) * .001))


def test_load_reads_each_member_once(tmp_path, monkeypatch):
    import numpy.lib.npyio as npyio
    data, rates = build_dev(write_tree(tmp_path / 'ibmGestureTrain'))
    save_dev(tmp_path / 'dev.npz', data, rates)
    reads = []; real = npyio.NpzFile.__getitem__
    monkeypatch.setattr(npyio.NpzFile, '__getitem__', lambda self, k: reads.append(k) or real(self, k))
    load_dev(tmp_path / 'dev.npz')
    assert max(reads.count(k) for k in set(reads)) == 1
