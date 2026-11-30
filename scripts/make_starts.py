import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'side_studies/dvsgesture_conv')]
from lsm_conference.baselines import calibrate_g_in  # noqa: E402
from lsm_conference.encode import encode  # noqa: E402
from lsm_conference.evaluate import weight_sha256  # noqa: E402
from lsm_conference.program import bin_views, network, simulate  # noqa: E402
from lsm_conference.records import Graph  # noqa: E402
from lsm_conference.reservoir import ReservoirSpec, input_scaling, make_reservoir  # noqa: E402
from lsm_conference.simulator import run_clips  # noqa: E402
from lsm_conference.splits import SEED as SPLIT_SEED, development_records  # noqa: E402

SEED, CALIBRATION_RECORDINGS, VERIFY_RECORDINGS, RATE_HZ, TOLERANCE = 1, 20, 8, (5., 50.), 1e-5
SPEC = ROOT / 'protocol/reservoir.json'


def fill(template, g_in, scale=None):
    out = template.replace('G_IN = None', f'G_IN = {float(g_in)!r}', 1)
    if scale is not None:
        out = out.replace('SCALE = None', 'SCALE = np.array([' + ', '.join(map(repr, map(float, scale))) + '])', 1)
    if 'G_IN = None' in out or 'SCALE = None' in out:
        raise ValueError('template constant not filled')
    return out


def phase_b_order(w_in):
    b = np.arange(w_in.shape[1]); half = w_in.shape[1] // 2
    out = np.empty_like(w_in); out[:, b] = w_in[:, (1 - b % 2) * half + b // 2]
    return out


def median_e_rate(src, raws, seed=SEED):
    net = network(src, seed); ro = net['readout']
    clips = [c for r in raws for c in bin_views(r, net['pool'], net['dt'], ro['view_ms'], ro['views'])]
    counts = simulate(src, seed, net, clips)['counts']
    return float(np.median(counts.sum(0)[net['excitatory']] / (len(clips) * ro['view_ms'] / 1000)))


def phase_b_features(kind, raws, g_in, rates):
    clips, durs = [], []
    for r in raws:
        _, c, d, _ = encode(r, 4, 16, 2000, 4); clips += c; durs += [float(x) for x in d]
    if kind == 'maass':
        spec = replace(ReservoirSpec.from_json(SPEC), g_in=g_in)
        return run_clips(clips, durs, make_reservoir(spec, rates, SEED), spec.model(), 32, 'float64')
    import wijesinghe
    return wijesinghe.run(wijesinghe.make_wijesinghe(500, 2048, SEED, g_in), clips, durs, 32, 'float64')


def verify(kind, src, raws, g_in, rates):
    net = network(src, SEED)
    clips = [c for r in raws for c in bin_views(r, 4, .001, 2000, 4)]
    mine = simulate(src, SEED, net, clips)
    feats, counts = phase_b_features(kind, raws, g_in, rates)
    out = {'max_abs_feature_diff': float(np.abs(mine['features'] - feats).max()),
           'spike_counts_equal': bool(np.array_equal(mine['counts'], counts)), 'recordings': len(raws)}
    if kind == 'maass':
        spec = replace(ReservoirSpec.from_json(SPEC), g_in=g_in)
        ref = make_reservoir(spec, rates, SEED)
        own = Graph(phase_b_order(net['w_in']), net['w_rec'], net['excitatory'])
        out |= {'phase_b_weight_sha256': weight_sha256(ref, spec.model()),
                'program_weight_sha256': weight_sha256(own, spec.model())}
    out['pass'] = out['max_abs_feature_diff'] <= TOLERANCE and out.get('phase_b_weight_sha256') == out.get(
        'program_weight_sha256')
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-root', required=True); ap.add_argument('--dev-npz', required=True)
    ap.add_argument('--phase-b-calibration', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    records = development_records(a.train_root)
    load = lambda r: np.load(Path(a.train_root) / r['path'], allow_pickle=False)
    calib = [load(records[i]) for i in np.random.default_rng(SPLIT_SEED).permutation(len(records))[:CALIBRATION_RECORDINGS]]
    pilot = set(json.loads((ROOT / 'protocol/pilot-c.json').read_text())['recordings'])
    check = [load(r) for r in records if r['path'] in pilot][:VERIFY_RECORDINGS]
    rates = np.load(a.dev_npz)['rates']; alpha = ReservoirSpec.from_json(SPEC).alpha
    g_m = json.loads(Path(a.phase_b_calibration).read_text())['g_in']
    report = {'maass': {'g_in': g_m, 'g_in_source': a.phase_b_calibration}}
    maass = fill((ROOT / 'starts/maass.py').read_text(), g_m, input_scaling(rates, alpha))
    w_template = (ROOT / 'starts/wijesinghe.py').read_text()
    g_w, hist = calibrate_g_in(lambda g: fill(w_template, g), lambda src: median_e_rate(src, calib), *RATE_HZ)
    report['wijesinghe'] = {'g_in': g_w, 'history': hist}
    for kind, src, g in (('maass', maass, g_m), ('wijesinghe', fill(w_template, g_w), g_w)):
        (out / f'{kind}.py').write_text(src)
        report[kind] |= {'median_e_rate_hz': median_e_rate(src, calib), 'verify': verify(kind, src, check, g, rates)}
    (out / 'starts.json').write_text(json.dumps(report, indent=1, default=float))
    print(json.dumps({k: v['verify'] for k, v in report.items()}, indent=1))


if __name__ == '__main__':
    main()
