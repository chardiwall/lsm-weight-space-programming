import numpy as np

G_IN = None
SCALE = None
N, NE, GRID, POSITION_SEED, LAMBDA, P_IN, DT, DELAY_STEPS = 500, 400, (10, 10, 5), 20261124, 2.0, 0.05, 0.001, 2
C = {'EE': 0.3, 'EI': 0.2, 'IE': 0.4, 'II': 0.1}
R = {'EE': 1.0, 'EI': 2.0, 'IE': 0.6333333333333333, 'II': 0.6333333333333333}
NEURON = {'tau_m_s': 0.03, 'tau_s_s': 0.003, 'threshold': 1.0, 'rest': 0.0, 'reset': 0.0, 'refractory_s': 0.002}
READOUT = {'tau_r_s': 0.02, 'windows': 4, 'views': 4, 'view_ms': 2000}


def pair(table, exc):
    pre = np.where(exc, 'E', 'I')
    return np.array([[table[x + y] for x in pre] for y in pre])


def card_order(w_in):
    c = np.arange(w_in.shape[1]); half = w_in.shape[1] // 2
    return w_in[:, 2 * (c % half) + 1 - c // half]


def build(seed):
    pos = np.stack(np.meshgrid(*[np.arange(k) for k in GRID], indexing='ij'), -1).reshape(-1, 3).astype(float)
    exc = np.ones(N, bool)
    exc[np.random.default_rng(POSITION_SEED).permutation(N)[:N - NE]] = False
    rng = np.random.default_rng(seed)
    d2 = ((pos[:, None] - pos[None]) ** 2).sum(-1)
    p = pair(C, exc) * np.exp(-d2 / LAMBDA ** 2)
    np.fill_diagonal(p, 0.)
    k_ee = p[np.ix_(exc, exc)].sum(1).mean()
    mask = rng.random((N, N)) < p
    w_rec = mask * pair(R, exc) / k_ee * rng.uniform(0, 2, (N, N))
    w_rec *= np.where(exc, 1., -1.)[None, :]
    j = len(SCALE)
    w_in = (rng.random((N, j)) < P_IN) * rng.uniform(0, 2, (N, j))
    w_in *= G_IN * SCALE[None, :]
    return {'dt': DT, 'pool': 4, 'positions': pos, 'population': (~exc).astype(int),
            'populations': [dict(NEURON, name='E', excitatory=True), dict(NEURON, name='I', excitatory=False)],
            'w_in': card_order(w_in), 'w_rec': w_rec, 'delays': np.full((N, N), DELAY_STEPS),
            'readout': dict(READOUT), 'w_out': np.zeros((11, READOUT['windows'] * N)), 'b_out': np.zeros(11)}


def init(network, batch):
    pops, pid, dt = network['populations'], network['population'], network['dt']
    per = {k: np.array([pops[i][k] for i in pid], float) for k in NEURON}
    bm, bs = np.exp(-dt / per['tau_m_s']), np.exp(-dt / per['tau_s_s'])
    same = np.isclose(per['tau_m_s'], per['tau_s_s'])
    gap = np.where(same, 1., per['tau_s_s'] - per['tau_m_s'])
    c = np.where(same, dt / per['tau_m_s'] * bm, per['tau_s_s'] / gap * (bs - bm))
    w, d = network['w_rec'], network['delays']
    lags = sorted({int(x) for x in np.unique(d[w != 0])})
    return {'k': 0, 'w_in_t': network['w_in'].T, 'parts': [(lag, (w * (d == lag)).T) for lag in lags],
            'queue': np.zeros((max(lags, default=0) + 2, batch, N)), 'v': np.tile(per['rest'], (batch, 1)),
            'i': np.zeros((batch, N)), 'release': np.zeros((batch, N), int), 'bm': bm, 'bs': bs, 'c': c,
            'threshold': per['threshold'], 'rest': per['rest'], 'reset': per['reset'],
            'ref': np.round(per['refractory_s'] / dt).astype(int)}


def step(state, input_t):
    k, q = state['k'], state['queue']
    slot = k % len(q)
    i = state['i'] + input_t @ state['w_in_t'] + q[slot]
    q[slot] = 0
    ok = k >= state['release']
    v = np.where(ok, state['rest'] + state['bm'] * (state['v'] - state['rest']) + state['c'] * i, state['rest'])
    fired = ok & (v >= state['threshold'])
    state.update(k=k + 1, i=state['bs'] * i, v=np.where(fired, state['reset'], v),
                 release=np.where(fired, k + 1 + state['ref'], state['release']))
    f = fired.astype(float)
    for lag, wt in state['parts']:
        q[(k + 1 + lag) % len(q)] += f @ wt
    return state, fired
