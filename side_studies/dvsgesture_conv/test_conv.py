"""Checks for conv.py: shapes, the hand-computed LIF/reset sequence, inhibitory sign, surrogate gradient, padding,
and that training lowers the loss on a separable toy. Run: python -m pytest side_studies/dvsgesture_conv -q"""
import jax
import jax.numpy as jnp
import numpy as np
from scipy.sparse import csr_matrix

import conv

IN = 2 * (3 * 32 + 3)          # input pixel (y=3, x=3), ON
OUT = (1 * 16 + 1) * 8         # output (y=1, x=1), channel 0: its SAME/stride-2 window spans input rows/cols 1..5


def one_pixel(t=6, weight=.6):
    w = np.zeros((conv.KERNEL, conv.KERNEL, 2, conv.CHANNELS), np.float32); w[:, :, 0, 0] = weight
    x = np.zeros((1, t, 2048), np.float32); x[0, :, IN] = 1
    return w, x


def test_shape_and_binary():
    s = np.asarray(conv.spikes(conv.init(0)['w'], np.ones((2, 8, 2048), np.float32)))
    assert s.shape == (2, 8, 2048) and set(np.unique(s)) <= {0., 1.}


def test_hand_computed_sequence():
    # u = 0.6 each step: v0 = 0.6; v1 = 0.6 beta + 0.6 = 1.17 >= 1 -> spike, reset; v2 = 0.6; v3 spikes ...
    s = np.asarray(conv.spikes(*one_pixel()))[0]
    assert s[:, OUT].tolist() == [0, 1, 0, 1, 0, 1]
    assert s[:, [c for c in range(2048) if c % 8]].sum() == 0  # channels 1..7 have zero weight


def test_negative_weight_never_spikes():
    assert np.asarray(conv.spikes(*one_pixel(weight=-.6))).sum() == 0


def test_surrogate_gradient_flows():
    w, x = one_pixel()
    g = jax.grad(lambda w: conv.spikes(w, jnp.asarray(x)).sum())(jnp.asarray(w))
    assert np.isfinite(g).all() and np.abs(g).sum() > 0


def test_encode_clips_drops_padding_steps():
    w, x = one_pixel(t=8)
    out = conv.encode_clips(w, [csr_matrix(x[0])], [3.], batch=2)
    assert out[0].shape == (8, 2048) and out[0][3:].nnz == 0 and out[0][:3].nnz > 0


def test_training_lowers_loss_on_separable_toy():
    rng = np.random.default_rng(0); clips, labels = [], []
    for i in range(32):
        x = np.zeros((8, 32, 32, 2), np.float32); half = slice(0, 16) if i % 2 else slice(16, 32)
        x[:, :, half, 0] = rng.random((8, 32, 16)) < .3
        clips.append(csr_matrix(x.reshape(8, 2048))); labels.append(i % 2)
    _, hist = conv.train(clips, labels, seed=0, epochs=15)
    assert hist[-1] < .5 * hist[0]
