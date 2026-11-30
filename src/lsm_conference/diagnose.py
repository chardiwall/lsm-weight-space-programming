import numpy as np
from scipy.sparse import vstack

from .dynamics import pairwise_correlation
from .geometry import effective_rank, participation_ratio, scatter_ratio
from .program import BIN_S, CLASSES, N, simulate

TOP, TAIL_S, PREFIX_MS, BIN50 = 50, .5, 500, 5


def _r(o):
    if isinstance(o, dict):
        return {str(k): _r(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [_r(v) for v in (o.tolist() if isinstance(o, np.ndarray) else o)]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(f'{o:.4g}') if np.isfinite(o) else None
    return o


def labels_of(net):
    names = [str(p.get('name', i)).replace('.', '_') for i, p in enumerate(net['populations'])]
    return [n if names.count(n) == 1 else f'{n}_{i}' for i, n in enumerate(names)]


def predict(net, features, views, drop=None):
    w = net['w_out'] if drop is None else np.where(drop[None, :], 0., net['w_out'])
    x = features.reshape(-1, views, features.shape[1])
    return (np.einsum('rvd,kd->rk', x, w) + views * net['b_out']).argmax(1)


def _performance(pred, labels, subjects):
    conf = np.zeros((CLASSES, CLASSES), int); np.add.at(conf, (labels, pred), 1)
    off = sorted((-conf[i, j], i, j) for i in range(CLASSES) for j in range(CLASSES) if i != j and conf[i, j])
    return {'accuracy': np.mean(pred == labels),
            'per_class_recall': [conf[c, c] / conf[c].sum() if conf[c].sum() else None for c in range(CLASSES)],
            'confusion': conf, 'top_confused': [{'true': i, 'pred': j, 'count': -n} for n, i, j in off[:5]],
            'per_subject_accuracy': {s: np.mean(pred[subjects == s] == labels[subjects == s]) for s in sorted(set(subjects))}}


def _decay(binned, view_bins, mask):
    a = binned[:, :, mask].astype(float).sum((0, 2)); base = a[max(0, view_bins - 10):view_bins].mean()
    hit = np.flatnonzero(a[view_bins:] < .1 * base)
    return None if base <= 0 else (hit[0] + 1) * BIN_S if hit.size else f'> {TAIL_S}'


def _history(binned, k0):
    a, b = binned[0::2].astype(int), binned[1::2].astype(int)
    return np.abs(a[:, k0:] - b[:, k0:]).sum(1).mean()


def _structure(net, names, masks):
    blocks = {}
    for a, ma in enumerate(masks):
        for b, mb in enumerate(masks):
            w = net['w_rec'][np.ix_(ma, mb)]; nz = w != 0; d = net['delays'][np.ix_(ma, mb)][nz]
            blocks[f'{names[b]}->{names[a]}'] = {
                'edges': nz.sum(), 'in_degree': nz.sum(1).mean(), 'sum': w.sum(),
                'abs_w_quantiles': np.quantile(np.abs(w[nz]), [0, .25, .5, .75, 1]) if nz.any() else None,
                'delay_steps_median': np.median(d) if d.size else None}
    inputs = {n: {'in_degree': (net['w_in'][m] != 0).sum(1).mean(), 'row_sum': net['w_in'][m].sum(1).mean()}
              for n, m in zip(names, masks)}
    return {'recurrent_blocks_pre->post': blocks, 'input': inputs}


def diagnostics(net, out, labels, subjects, probe):
    ro = net['readout']; v, w = ro['views'], ro['windows']; pid = net['population']
    names = labels_of(net); masks = [pid == i for i in range(len(names))]
    acc = lambda drop: np.mean(predict(net, out['features'], v, drop) == labels)
    x = out['features'].reshape(-1, w, N); rate = out['counts'] / (ro['view_ms'] / 1000)
    by_rec = rate.reshape(-1, v, N).mean(1); nu = rate.mean(0)
    present = [c for c in range(CLASSES) if (labels == c).any()]
    b = out['binned'].astype(float); nb = b.shape[1] // BIN50 * BIN50
    b50 = b[:, :nb].reshape(len(b), -1, BIN50, N).sum(2) / (BIN50 * BIN_S)
    sync = [s for s in (pairwise_correlation(t, 1) for t in out['binned']) if s is not None]
    exc_drive, inh_drive = (np.clip(net['w_rec'], 0, None) @ nu).sum(), (-np.clip(net['w_rec'], None, 0) @ nu).sum()
    w3 = net['w_out'].reshape(CLASSES, w, N); norm = np.sqrt((w3 ** 2).sum((0, 1))); push = w3.sum(1).argmax(0)
    width = 128 // net['pool']; xm = x.reshape(len(labels), v, -1).mean(1)

    def field(i):
        row = net['w_in'][i]; ch = int(row.argmax())
        return {'x': ch % width, 'y': ch % width ** 2 // width, 'polarity': ch // width ** 2} if row.any() else None

    hist = None if probe['history'] is None else {
        'reservoir': _history(probe['history'], probe['prefix_bins']),
        'w_rec_zero': _history(probe['history_control'], probe['prefix_bins'])}
    total = out['counts'].sum(0)
    return _r({
        'performance': _performance(predict(net, out['features'], v), labels, subjects),
        'class_responses': {
            'rate_hz_by_class': {n: [by_rec[labels == c][:, m].mean() if c in present else None
                                     for c in range(CLASSES)] for n, m in zip(names, masks)},
            'feature_by_window': {n: {'mean': x[:, :, m].mean((0, 2)), 'sd': x[:, :, m].std((0, 2))}
                                  for n, m in zip(names, masks)}},
        'activity_health': {
            'rate_hz_50ms': {n: b50[:, :, m].mean((0, 2)) for n, m in zip(names, masks)},
            'mean_rate_hz': {n: nu[m].mean() for n, m in zip(names, masks)},
            'silent_fraction': {n: np.mean(total[m] == 0) for n, m in zip(names, masks)},
            'saturated_fraction': {n: np.mean(nu[m] > .5 / net['refractory_s'][m]) for n, m in zip(names, masks)},
            'recurrent_drive': {'excitatory': exc_drive, 'inhibitory': inh_drive,
                                'ratio': exc_drive / inh_drive if inh_drive > 0 else None},
            'synchrony_10ms': np.mean(sync) if sync else None},
        'memory': {
            'decay_s_to_10pct': {n: _decay(probe['tail'], probe['view_bins'], m) for n, m in zip(names, masks)},
            'history_difference_spikes_per_neuron': hist,
            'accuracy_without_window': [acc(np.arange(w * N) // N == k) for k in range(w)]},
        'representation': {'participation_ratio': participation_ratio(xm), 'effective_rank': effective_rank(xm),
                           'scatter_ratio': scatter_ratio(xm, labels)},
        'attribution': {
            'top_readout_neurons': [{'neuron': i, 'population': names[pid[i]], 'w_out_norm': norm[i],
                                     'pushes_class': push[i], 'receptive_field': field(i)}
                                    for i in np.argsort(-norm, kind='stable')[:TOP]],
            'accuracy_without_population': {n: acc(np.tile(m, w)) for n, m in zip(names, masks)}},
        'structure': _structure(net, names, masks)})


def run_probes(src, seed, net, clips, labels, timeout_s=3600):
    ro = net['readout']; q = round(net['dt'] * 1e6)
    first = [int(np.flatnonzero(labels == c)[0]) * ro['views'] for c in range(CLASSES) if (labels == c).any()]
    tail = simulate(src, seed, net, [clips[i] for i in first], round(TAIL_S * 1e6) // q, timeout_s=timeout_s)
    p_ms = min(PREFIX_MS, ro['view_ms'] // 20 * 10); p = p_ms * 1000 // q
    probe = {'tail': tail['binned'], 'view_bins': ro['view_ms'] // 10, 'prefix_bins': p_ms // 10,
             'history': None, 'history_control': None}
    if p:
        pairs = []
        for k in range(len(first)):
            a, b, s = (clips[first[(k + j) % len(first)]] for j in range(3))
            pairs += [vstack([a[:p], s[:p]]).tocsr(), vstack([b[:p], s[:p]]).tocsr()]
        probe['history'] = simulate(src, seed, net, pairs, timeout_s=timeout_s)['binned']
        probe['history_control'] = simulate(src, seed, net, pairs, zero_rec=True, timeout_s=timeout_s)['binned']
    return probe
