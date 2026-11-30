import ast
import builtins
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack

from .features import FilterAccumulator

N, CLASSES, MAX_POPULATIONS, MIN_POPULATION = 500, 11, 8, 20
DTS, POOLS = (.00025, .0005, .001, .002), (2, 4)
MAX_WINDOWS, MAX_VIEWS, MAX_VIEW_MS = 8, 4, 4000
BIN_S, BATCH, THREADS, SRC = .01, 32, 2, str(Path(__file__).resolve().parents[1])
WORKERS = max(1, len(os.sched_getaffinity(0)) // THREADS)
ENV = {k: str(THREADS) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}
IMPORTS = {'numpy', 'math'}
NAMES = {'open', 'eval', 'exec', 'compile', 'globals', 'locals', 'vars', 'getattr', 'setattr', 'delattr', 'input',
         'breakpoint', 'memoryview', 'help', 'exit', 'quit', 'type', 'object', 'super', 'print'}
ATTRS = {'load', 'loads', 'save', 'savez', 'savez_compressed', 'savetxt', 'loadtxt', 'genfromtxt', 'fromfile',
         'fromregex', 'tofile', 'dump', 'dumps', 'memmap', 'DataSource', 'lib', 'ctypeslib', 'f2py', 'testing',
         'distutils', 'os', 'sys'}
SAFE = ('abs', 'all', 'any', 'bool', 'dict', 'divmod', 'enumerate', 'filter', 'float', 'frozenset', 'int',
        'isinstance', 'iter', 'len', 'list', 'map', 'max', 'min', 'next', 'pow', 'range', 'reversed', 'round', 'set',
        'slice', 'sorted', 'str', 'sum', 'tuple', 'zip', '__build_class__', 'ArithmeticError', 'Exception',
        'IndexError', 'KeyError', 'RuntimeError', 'TypeError', 'ValueError', 'ZeroDivisionError')
ARRAYS = ('population', 'w_in', 'w_rec', 'delays', 'w_out', 'b_out', 'positions')


class InvalidProgram(Exception):
    pass


def need(ok, message):
    if not ok:
        raise InvalidProgram(message)


def check_source(src):
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        raise InvalidProgram(f'syntax error: {e}')
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or '']
            names = [] if isinstance(node, ast.Import) else [a.name for a in node.names]
            parts = [p for m in mods for p in m.split('.')[1:]] + names
            need(getattr(node, 'level', 0) == 0 and all(m.split('.')[0] in IMPORTS for m in mods)
                 and not any(p in ATTRS or p.startswith('_') for p in parts), f'import not allowed: {mods} {names}')
        if isinstance(node, ast.Name):
            need(node.id not in NAMES and not node.id.startswith('__'), f'name not allowed: {node.id}')
        if isinstance(node, ast.Attribute):
            need(node.attr not in ATTRS and not node.attr.startswith('_'), f'attribute not allowed: {node.attr}')
    defined = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    for name in ('build', 'init', 'step'):
        need(name in defined, f'program must define {name}()')


def read_diagnosis(src):
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and [getattr(t, 'id', None) for t in node.targets] == ['DIAGNOSIS']:
            return ast.literal_eval(node.value)
    return None


def _import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name.split('.')[0] not in IMPORTS:
        raise ImportError(f'import not allowed: {name}')
    return __import__(name, globals, locals, fromlist, level)


def _plain(o):
    return np.asarray(o).tolist()


def weight_hash(net):
    h = hashlib.sha256()
    for k in sorted(net):
        v = net[k]; h.update(k.encode())
        if isinstance(v, np.ndarray):
            h.update(f'{v.dtype}{v.shape}'.encode() + np.ascontiguousarray(v).tobytes())
        else:
            h.update(json.dumps(v, sort_keys=True, default=_plain).encode())
    return h.hexdigest()


def _finite(o):
    if isinstance(o, dict):
        return all(_finite(v) for v in o.values())
    if isinstance(o, (list, tuple)):
        return all(_finite(v) for v in o)
    a = np.asarray(o) if isinstance(o, (np.ndarray, float, np.floating)) else None
    return a is None or a.dtype.kind not in 'fc' or bool(np.isfinite(a).all())


def _meta(ns, seed):
    net = ns['build'](seed); h = weight_hash(net)
    need(weight_hash(ns['build'](seed)) == h, 'build(seed) is not deterministic')
    spec = {k: net[k] for k in ('dt', 'pool', 'populations', 'readout')}
    arrays = {k: np.asarray(net[k]) for k in ARRAYS if k in net}
    return arrays | {'spec': np.array(json.dumps(spec, default=_plain)), 'hash': np.array(h)}


def _run(ns, req):
    net = ns['build'](int(req['seed'])); h = weight_hash(net)
    if bool(req['zero_rec']):
        net['w_rec'] = np.zeros_like(np.asarray(net['w_rec'], float))
    b, c, steps, tail = (int(req[k]) for k in ('batch', 'channels', 'steps', 'tail'))
    x = csr_matrix((req['data'], req['indices'], req['indptr']), shape=(steps, b * c))
    dt, ro = float(net['dt']), net['readout']
    acc = FilterAccumulator(b * N, steps * dt, float(ro['tau_r_s']), int(ro['windows']))
    per = round(BIN_S / dt); total = steps + tail
    binned = np.zeros((b, -(-total // per), N), np.uint16); counts = np.zeros((b, N))
    state, zero = ns['init'](net, b), np.zeros((b, c), np.float32)
    for k in range(total):
        state, s = ns['step'](state, x[k].toarray().reshape(b, c) if k < steps else zero)
        s = np.asarray(s)
        need(s.shape == (b, N) and bool(np.isin(s, (0, 1)).all()), f'step {k}: spikes must be 0/1 of shape ({b}, {N})')
        s = s.astype(np.float64)
        if k < steps:
            acc.advance((k + 1) * dt, s.ravel())
            counts += s if k < steps - 1 else 0
        binned[:, k // per] += s.astype(np.uint16)
    need(_finite(state), 'nonfinite network state')
    feats = acc.features().reshape(int(ro['windows']), b, N).transpose(1, 0, 2).reshape(b, -1)
    return {'features': feats, 'counts': counts, 'binned': binned, 'hash': np.array(h)}


def serve():
    req = dict(np.load(io.BytesIO(sys.stdin.buffer.read()), allow_pickle=False))
    try:
        src = str(req['source']); check_source(src)
        ns = {'__builtins__': {k: getattr(builtins, k) for k in SAFE} | {'__import__': _import}, '__name__': 'program'}
        exec(compile(src, 'program.py', 'exec'), ns)
        out = _meta(ns, int(req['seed'])) if str(req['mode']) == 'meta' else _run(ns, req)
    except Exception as e:
        sys.stderr.write(f'{type(e).__name__}: {e}'); sys.exit(3)
    buf = io.BytesIO(); np.savez(buf, **out); sys.stdout.buffer.write(buf.getvalue())


def _call(request, timeout_s):
    need(timeout_s > 0, 'wall-time cap exceeded')
    buf = io.BytesIO(); np.savez(buf, **request)
    boot = f'import sys; sys.path.insert(0, {SRC!r}); from lsm_conference.program import serve; serve()'
    with tempfile.TemporaryDirectory() as cwd:
        try:
            r = subprocess.run([sys.executable, '-I', '-c', boot], input=buf.getvalue(), capture_output=True,
                               timeout=timeout_s, env=ENV, cwd=cwd)
        except subprocess.TimeoutExpired:
            raise InvalidProgram('wall-time cap exceeded')
    need(r.returncode == 0, r.stderr.decode(errors='replace')[-2000:])
    return dict(np.load(io.BytesIO(r.stdout), allow_pickle=False))


def validate(net):
    pops, pid, ro = net['populations'], net['population'], net['readout']
    need(net['dt'] in DTS and net['pool'] in POOLS, f'dt must be one of {DTS} and pool one of {POOLS}')
    need(isinstance(pops, list) and 1 <= len(pops) <= MAX_POPULATIONS, f'1 to {MAX_POPULATIONS} populations')
    need(all(isinstance(p, dict) and isinstance(p.get('excitatory'), bool)
             and float(p.get('refractory_s', 0)) > 0 for p in pops), 'each population needs excitatory, refractory_s')
    need(pid.shape == (N,) and pid.dtype.kind in 'iu' and 0 <= pid.min() and pid.max() < len(pops),
         f'population must be ({N},) integer ids')
    need(np.bincount(pid, minlength=len(pops)).min() >= MIN_POPULATION, f'each population needs >= {MIN_POPULATION}')
    need(isinstance(ro, dict) and float(ro.get('tau_r_s', 0)) > 0 and ro.get('windows') in range(1, MAX_WINDOWS + 1)
         and ro.get('views') in range(1, MAX_VIEWS + 1) and ro.get('view_ms') in range(1, MAX_VIEW_MS + 1)
         and round(ro['view_ms'] * 1000) % round(net['dt'] * 1e6) == 0, 'invalid readout observation')
    shapes = {'w_in': (N, 2 * (128 // net['pool']) ** 2), 'w_rec': (N, N), 'delays': (N, N),
              'w_out': (CLASSES, ro['windows'] * N), 'b_out': (CLASSES,)}
    for k, shape in shapes.items():
        a = net.get(k)
        need(a is not None and a.shape == shape and a.dtype.kind in 'fiu' and bool(np.isfinite(a).all()),
             f'{k} must be finite numbers of shape {shape}')
    need(net['delays'].dtype.kind in 'iu' and (net['delays'] >= 0).all(), 'delays must be integers >= 0')
    need((net['w_in'] >= 0).all(), 'w_in must be nonnegative')
    exc = np.array([pops[i]['excitatory'] for i in pid])
    need((net['w_rec'][:, exc] >= 0).all() and (net['w_rec'][:, ~exc] <= 0).all(), "Dale's law violated in w_rec")
    net['excitatory'] = exc
    net['refractory_s'] = np.array([float(pops[i]['refractory_s']) for i in pid])
    net.setdefault('positions', np.zeros((N, 3)))


def network(src, seed, timeout_s=600):
    check_source(src)
    out = _call({'mode': 'meta', 'source': src, 'seed': seed}, timeout_s)
    net = {k: out[k] for k in ARRAYS if k in out} | json.loads(str(out['spec'])) | {'hash': str(out['hash'])}
    try:
        validate(net)
    except (KeyError, TypeError, AttributeError, ValueError, IndexError) as e:
        raise InvalidProgram(f'invalid network: {type(e).__name__}: {e}')
    return net


def simulate(src, seed, net, clips, tail_steps=0, zero_rec=False, timeout_s=3600, batch=BATCH):
    deadline = time.monotonic() + timeout_s

    def run(lo):
        x = hstack(clips[lo:lo + batch]).tocsr()
        req = {'mode': 'run', 'source': src, 'seed': seed, 'tail': tail_steps, 'zero_rec': zero_rec,
               'batch': len(clips[lo:lo + batch]), 'channels': clips[lo].shape[1], 'steps': x.shape[0],
               'data': x.data, 'indices': x.indices, 'indptr': x.indptr}
        out = _call(req, deadline - time.monotonic())
        need(str(out['hash']) == net['hash'], 'build(seed) differs between runs')
        need(bool(np.isfinite(out['features']).all()), 'nonfinite features')
        return out

    with ThreadPoolExecutor(WORKERS) as pool:
        outs = list(pool.map(run, range(0, len(clips), batch)))
    return {k: np.concatenate([o[k] for o in outs]) for k in ('features', 'counts', 'binned')}


def bin_views(raw, pool, dt, view_ms, views):
    x, y, p = (raw[:, i].astype(np.int64) for i in range(3))
    ticks = (raw[:, 3] * 1000).astype(np.int64); ticks -= ticks[0]
    w, q = 128 // pool, round(dt * 1e6)
    channel = p * w * w + (y // pool) * w + x // pool
    last = max(0, (int(ticks[-1]) + 1000) // 1000 - view_ms)
    starts = [last // 2] if views == 1 else np.linspace(0, last, views).astype(int)
    steps, out = view_ms * 1000 // q, []
    for s in starts:
        keep = (ticks >= s * 1000) & (ticks < (s + view_ms) * 1000)
        k = (ticks[keep] - s * 1000 + q - 1) // q; ok = k < steps
        out.append(csr_matrix((np.ones(ok.sum(), np.float32), (k[ok], channel[keep][ok])), shape=(steps, 2 * w * w)))
    return out
