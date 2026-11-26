"""Trained spiking convolution front end for DVS Gesture (side study S1/S2). Every setting here is UNVERIFIED.

Input: one view csr (T, 2048), h = 1 ms steps, channel = 2 (y*32 + x) + OFF (lsm_conference.encode, factor 4),
so a dense row reshapes to x[k] (32, 32, 2) NHWC with polarity ON = 0, OFF = 1.
Layer, discrete time, beta = exp(-h / TAU_M_S) (exact decay of dv/dt = -v / tau_m between steps):
  u[k] = (W * x[k])                        conv KERNEL x KERNEL, stride 2, SAME, 2 -> CHANNELS, no bias; W signed
  v[k] = beta v[k-1] (1 - s[k-1]) + u[k]   input arrives at the step start; reset to 0 after a spike
  s[k] = H(v[k] - 1)                       threshold 1 (dimensionless); output (16, 16, 8) -> 2,048 channels,
                                           channel = (y*16 + x)*8 + c
Surrogate dH/dv = 1 / (1 + K |v - 1|)^2 (fast sigmoid, Zenke & Ganguli 2018, Neural Comput. 30:1514; Neftci, Mostafa &
Zenke 2019, IEEE Signal Process. Mag. 36(6):51; Cited, not yet in research_notes). The reset term is not differentiated.
Training head, discarded after training: mean s over WINDOWS equal step windows (WINDOWS*2048,) -> linear -> 11
logits; softmax cross-entropy; Adam (jax.example_libraries.optimizers), fixed epochs, no early stopping.
Event ordering downstream: a conv spike at step k is a reservoir input event at step k (no added delay).
"""
import jax
import jax.numpy as jnp
import numpy as np
from jax.example_libraries import optimizers
from scipy.sparse import csr_matrix

SIDE, CHANNELS, KERNEL, STRIDE = 32, 8, 5, 2
TAU_M_S, STEP_S, K, WINDOWS, CLASSES = .02, .001, 10., 4, 11
LR, EPOCHS, BATCH = 1e-3, 30, 16


@jax.custom_jvp
def spike(x):
    """Heaviside of x = v - threshold."""
    return (x >= 0).astype(x.dtype)


@spike.defjvp
def _spike_jvp(primals, tangents):
    (x,), (t,) = primals, tangents
    return spike(x), t / (1 + K * jnp.abs(x)) ** 2


def init(seed):
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
    fan_in = KERNEL * KERNEL * 2
    out = (SIDE // STRIDE) ** 2 * CHANNELS
    return {'w': jax.random.normal(k1, (KERNEL, KERNEL, 2, CHANNELS), jnp.float32) * np.float32((2 / fan_in) ** .5),
            'a': jax.random.normal(k2, (WINDOWS * out, CLASSES), jnp.float32) * np.float32(.01),
            'c': jnp.zeros(CLASSES, jnp.float32)}


def spikes(w, x):
    """w (KERNEL, KERNEL, 2, CHANNELS) HWIO; x (B, T, 2048) input counts -> s (B, T, 2048) spikes in {0, 1}."""
    b, t, _ = x.shape
    u = jax.lax.conv_general_dilated(x.reshape(b * t, SIDE, SIDE, 2), w, (STRIDE, STRIDE), 'SAME',
                                     dimension_numbers=('NHWC', 'HWIO', 'NHWC'))   # conv is linear: all T at once
    u = u.reshape(b, t, -1).swapaxes(0, 1)                                          # (T, B, 2048)
    beta = np.float32(np.exp(-STEP_S / TAU_M_S))

    def step(carry, uk):
        v, s = carry
        v = beta * v * (1 - jax.lax.stop_gradient(s)) + uk                         # v[k] = beta v (1 - s) + u[k]
        s = spike(v - 1.)                                                           # s[k] = H(v[k] - 1)
        return (v, s), s

    zero = jnp.zeros(u.shape[1:], u.dtype)
    return jax.lax.scan(step, (zero, zero), u)[1].swapaxes(0, 1)


def loss_fn(p, x, y):
    s = spikes(p['w'], x)                                                           # (B, T, N)
    b, t, n = s.shape
    r = s[:, :t // WINDOWS * WINDOWS].reshape(b, WINDOWS, -1, n).mean(2).reshape(b, -1)  # (B, WINDOWS*N) rates
    logp = jax.nn.log_softmax(r @ p['a'] + p['c'])
    return -jnp.mean(logp[jnp.arange(b), y])


def train(clips, labels, seed, epochs=EPOCHS):
    """clips [csr (T, 2048)] fitting views only, labels (V,). Returns conv weights w (numpy) and per-epoch mean loss."""
    init_fn, update, get = optimizers.adam(LR)
    state = init_fn(init(seed))

    @jax.jit
    def step(i, state, x, y):
        loss, g = jax.value_and_grad(loss_fn)(get(state), x, y)
        return update(i, g, state), loss

    rng, labels, i, hist = np.random.default_rng(seed), np.asarray(labels), 0, []
    for _ in range(epochs):
        order, losses = rng.permutation(len(clips)), []
        for lo in range(0, len(order) - BATCH + 1, BATCH):  # partial last batch dropped: one compiled shape
            idx = order[lo:lo + BATCH]
            state, loss = step(i, state, np.stack([clips[j].toarray() for j in idx]), labels[idx])
            losses.append(float(loss)); i += 1
        hist.append(float(np.mean(losses)))
        print(f'conv epoch {len(hist)}/{epochs} loss {hist[-1]:.4f}', flush=True)
    return np.asarray(get(state)['w']), hist


def encode_clips(w, clips, durations_ms, batch=BATCH):
    """Frozen layer on every clip -> [csr (T, 2048)] spike clips; steps k >= duration (padding) carry no spikes."""
    run, out = jax.jit(spikes), []
    for lo in range(0, len(clips), batch):
        idx = list(range(lo, min(lo + batch, len(clips)))); real = len(idx)
        idx += [idx[-1]] * (batch - real)  # pad by repetition so one compiled shape serves every batch
        s = np.array(run(w, np.stack([clips[i].toarray() for i in idx])))[:real]
        for i, si in zip(idx, s):
            si[int(np.ceil(durations_ms[i])):] = 0
            out.append(csr_matrix(si))
    return out
