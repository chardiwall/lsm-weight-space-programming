import numpy as np
import pytest

from lsm_conference.program import InvalidProgram, bin_views, check_source, network, read_diagnosis, simulate

TINY = '''
import numpy as np

DIAGNOSIS = {"observation": "o", "component": "c", "intervention": "i",
             "predicted_effect": {"metric": "performance.accuracy", "direction": "up", "min_change": 0.01}}


def build(seed):
    rng = np.random.default_rng(seed)
    population = np.repeat([0, 1], [400, 100])
    w_rec = rng.uniform(0, 1, (500, 500)) * (population == 0)[None, :] - (population == 1)[None, :] * 0.5
    return {"dt": 0.001, "pool": 4, "population": population,
            "populations": [{"name": "E", "excitatory": True, "refractory_s": 0.002},
                            {"name": "I", "excitatory": False, "refractory_s": 0.002}],
            "w_in": np.zeros((500, 2048)), "w_rec": w_rec, "delays": np.ones((500, 500), int),
            "readout": {"tau_r_s": 0.02, "windows": 2, "views": 1, "view_ms": 20},
            "w_out": np.zeros((11, 1000)), "b_out": np.zeros(11)}


def init(network, batch):
    return {"k": 0}


def step(state, input_t):
    return {"k": state["k"] + 1}, (input_t[:, :500] > 0) * SPIKE
'''


def program(spike='1', **swap):
    src = TINY.replace('SPIKE', spike)
    for a, b in swap.items():
        src = src.replace(a, b)
    return src


@pytest.mark.parametrize('bad', ['import os', 'from numpy import load', 'x = open("f")', 'x = eval("1")',
                                 'x = np.load("f")', 'x = (1).__class__', 'import numpy.lib', 'x = __builtins__'])
def test_sandbox_rejects_forbidden_code(bad):
    with pytest.raises(InvalidProgram):
        check_source(program() + '\n' + bad + '\n')


def test_required_functions():
    with pytest.raises(InvalidProgram, match='step'):
        check_source(program().replace('def step', 'def other'))


def test_diagnosis_is_read_without_running():
    assert read_diagnosis(program())['predicted_effect']['direction'] == 'up'
    assert read_diagnosis('x = 1') is None


def test_network_is_validated_and_hashed():
    net = network(program(), 1)
    assert net['excitatory'].sum() == 400 and len(net['hash']) == 64
    assert net['hash'] == network(program(), 1)['hash'] != network(program(), 2)['hash']


@pytest.mark.parametrize('swap', [{'* 0.5': '* -0.5'}, {'"dt": 0.001': '"dt": 0.003'},
                                  {'[400, 100]': '[490, 10]'}, {'np.zeros(11)': 'np.zeros(11) * np.nan'},
                                  {'"windows": 2': '"windows": 9'}, {'np.zeros((500, 2048))': '-np.ones((500, 2048))'}])
def test_invalid_networks(swap):
    with pytest.raises(InvalidProgram):
        network(program(**swap), 1)


def test_nondeterministic_build_is_invalid():
    with pytest.raises(InvalidProgram, match='deterministic'):
        network(program(**{'default_rng(seed)': 'default_rng()'}), 1)


def clip(steps, events):
    from scipy.sparse import csr_matrix
    rows, cols = zip(*events)
    return csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(steps, 2048))


def test_simulation_counts_windows_and_tail():
    src = program(); net = network(src, 1)
    out = simulate(src, 1, net, [clip(20, [(2, 0), (15, 1), (19, 2)]), clip(20, [(0, 3)])], tail_steps=30)
    assert out['features'].shape == (2, 1000) and out['binned'].shape == (2, 5, 500)
    assert out['counts'][0, :3].tolist() == [1, 1, 0] and out['counts'][1, 3] == 1
    f = out['features'][0].reshape(2, 500)
    assert f[0, 0] > 0 and f[0, 1] == 0 and f[1, 1] > 0 and f[:, 2].sum() == 0
    assert out['binned'][0, 0, 0] == 1 and out['binned'][0, 1, 2] == 1


@pytest.mark.parametrize('spike', ['2', 'np.nan'])
def test_bad_spikes_are_invalid(spike):
    src = program(spike); net = network(src, 1)
    with pytest.raises(InvalidProgram):
        simulate(src, 1, net, [clip(20, [(1, 0)])])


def test_wall_time_cap():
    src = program(**{'return {"k": 0}': 'while True:\n        pass'}); net = network(src, 1)
    with pytest.raises(InvalidProgram, match='wall-time'):
        simulate(src, 1, net, [clip(20, [(1, 0)])], timeout_s=3)


def test_binning_at_dt_and_channel_layout():
    raw = np.array([[4, 0, 1, 0.], [4, 0, 1, 1.], [4, 0, 1, 1.5], [127, 127, 0, 5000.]])
    a = bin_views(raw, 4, .001, 3, 2)[0].toarray()
    assert a.shape == (3, 2048) and a[0, 1025] == 1 and a[1, 1025] == 1 and a[2, 1025] == 1
    b = bin_views(raw, 4, .0005, 2, 2)[0].toarray()
    assert b.shape == (4, 2048)
    views = bin_views(raw, 2, .001, 1000, 2)
    assert len(views) == 2 and views[1].shape == (1000, 8192) and views[1][999, 4095] == 1


def test_parallel_batches_give_the_same_result():
    src = program(); net = network(src, 1)
    clips = [clip(20, [(k % 20, k)]) for k in range(7)]
    a, b = simulate(src, 1, net, clips, batch=2), simulate(src, 1, net, clips)
    assert all(np.array_equal(a[k], b[k]) for k in a) and a['counts'][:, :7].trace() == 7
