import numpy as np

G_IN = None
N, NE, CHANNELS, DT, SUBSTEPS, P_IN = 500, 400, 2048, 0.001, 2, 0.1
E_EXC, TAU_GE_S, TAU_GI_S, V_START_BELOW_REST = 0.0, 0.001, 0.002, 40.0
P_NATIVE, N_NATIVE = {'EE': 0.4, 'EI': 0.4, 'IE': 0.5, 'II': 0.0}, {'E': 800, 'I': 200}
E_NEURON = {'name': 'E', 'excitatory': True, 'tau_m_s': 0.1, 'rest': -65.0, 'reset': -65.0, 'threshold': -52.0,
            'e_inh': -100.0, 'refractory_s': 0.005}
I_NEURON = {'name': 'I', 'excitatory': False, 'tau_m_s': 0.01, 'rest': -60.0, 'reset': -45.0, 'threshold': -40.0,
            'e_inh': -85.0, 'refractory_s': 0.002}
READOUT = {'tau_r_s': 0.02, 'windows': 4, 'views': 4, 'view_ms': 2000}
CONSTANTS = ('tau_m_s', 'rest', 'reset', 'threshold', 'e_inh', 'refractory_s')


def card_order(w_in):
    c = np.arange(w_in.shape[1]); half = w_in.shape[1] // 2
    return w_in[:, 2 * (c % half) + 1 - c // half]


def build(seed):
    count = {'E': NE, 'I': N - NE}; exc = np.arange(N) < NE
    rng = np.random.default_rng(seed)
    w = {'E': np.zeros((N, NE), np.float32), 'I': np.zeros((N, N - NE), np.float32)}
    for key, p in P_NATIVE.items():
        x, y = key
        rows = slice(0, NE) if y == 'E' else slice(NE, N)
        shape = (count[y], count[x])
        w[x][rows] = (rng.random(shape) < p * N_NATIVE[x] / count[x]) * rng.uniform(0, 1, shape)
    np.fill_diagonal(w['E'][:NE], 0.)
    w_in = (rng.random((N, CHANNELS)) < P_IN) * exc[:, None] * rng.uniform(0, 1, (N, CHANNELS)) * G_IN
    return {'dt': DT, 'pool': 4, 'population': (~exc).astype(int), 'populations': [dict(E_NEURON), dict(I_NEURON)],
            'w_in': card_order(w_in), 'w_rec': np.concatenate([w['E'], -w['I']], 1).astype(float),
            'delays': np.zeros((N, N), int), 'readout': dict(READOUT),
            'w_out': np.zeros((11, READOUT['windows'] * N)), 'b_out': np.zeros(11)}


def init(network, batch):
    pops, pid, w = network['populations'], network['population'], network['w_rec']
    per = {k: np.array([pops[i][k] for i in pid], float) for k in CONSTANTS}
    exc = np.array([pops[i]['excitatory'] for i in pid])
    delta = network['dt'] / SUBSTEPS
    zero = np.zeros((batch, N))
    return {'s': 0, 'delta': delta, 'per': per, 'exc': exc, 'w_e_t': w[:, exc].T, 'w_i_t': -w[:, ~exc].T,
            'w_in_t': network['w_in'].T, 'ref': np.round(per['refractory_s'] / delta).astype(int),
            'ge_decay': np.exp(-delta / TAU_GE_S), 'gi_decay': np.exp(-delta / TAU_GI_S),
            'v': np.tile(per['rest'] - V_START_BELOW_REST, (batch, 1)), 'ge': zero, 'gi': zero.copy(),
            'release': np.zeros((batch, N), int), 'fired': np.zeros((batch, N), bool)}


def substep(state, drive):
    p, spikes = state['per'], state['fired'].astype(float)
    ge = state['ge'] + drive + spikes[:, state['exc']] @ state['w_e_t']
    gi = state['gi'] + spikes[:, ~state['exc']] @ state['w_i_t']
    g = 1 + ge + gi
    v_inf = (p['rest'] + ge * E_EXC + gi * p['e_inh']) / g
    ok = state['s'] >= state['release']
    v = np.where(ok, v_inf + (state['v'] - v_inf) * np.exp(-state['delta'] * g / p['tau_m_s']), p['reset'])
    fired = ok & (v > p['threshold'])
    state.update(v=np.where(fired, p['reset'], v), ge=ge * state['ge_decay'], gi=gi * state['gi_decay'],
                 release=np.where(fired, state['s'] + 1 + state['ref'], state['release']), fired=fired,
                 s=state['s'] + 1)
    return fired


def step(state, input_t):
    first = substep(state, input_t @ state['w_in_t'])
    spikes = first.copy()
    for _ in range(SUBSTEPS - 1):
        spikes |= substep(state, np.zeros_like(state['ge']))
    return state, spikes
