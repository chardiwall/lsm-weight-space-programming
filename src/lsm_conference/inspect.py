"""Read-only inspection of one reservoir graph for the LLM arm (B7). Opens only the given graph.npz.

  python -m lsm_conference.inspect graph.npz summary
  python -m lsm_conference.inspect graph.npz neurons --ids a:b
  python -m lsm_conference.inspect graph.npz edges --ids a:b      (at most MAX_ROWS rows)
graph.npz: w_rec (N post, N pre) of the incumbent, edges (E, 2) (post, pre) = edge IDs, mult (E,) cumulative
multiplier against T, excitatory (N,), positions (N, 3), w_in_sum (N,) total input weight per neuron.
"""
import argparse
import io

import numpy as np

from .patch import CLIP

MAX_ROWS = 1000
PAIRS = ('EE', 'EI', 'IE', 'II')


def save_inspection_graph(path, graph, edges, mult, positions):
    w = graph.w_rec.copy(); w[edges[:, 0], edges[:, 1]] *= mult
    buf = io.BytesIO()
    np.savez(buf, w_rec=w, edges=edges, mult=mult, excitatory=graph.excitatory, positions=positions,
             w_in_sum=graph.w_in.sum(1))
    with open(path, 'wb') as f:
        f.write(buf.getvalue())


def _range(s, n):
    a, b = (int(x) for x in s.split(':'))
    return range(max(0, a), min(n, b))


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m lsm_conference.inspect')
    ap.add_argument('graph'); ap.add_argument('view', choices=['summary', 'neurons', 'edges'])
    ap.add_argument('--ids', default='0:50')
    a = ap.parse_args(argv)
    with open(a.graph, 'rb') as f:
        z = dict(np.load(io.BytesIO(f.read())))
    w, e, m, exc = z['w_rec'], z['edges'], z['mult'], z['excitatory']
    cls = np.array([('E' if exc[p] else 'I') + ('E' if exc[q] else 'I') for q, p in e])  # pre class + post class
    if a.view == 'summary':
        print(f'neurons {len(exc)} (E {exc.sum()}, I {(~exc).sum()}); edges {len(e)}; clip [{CLIP[0]:g}, {CLIP[1]:g}]')
        print('pair  edges  mean_|w|  mean_mult')
        for k in PAIRS:
            s = cls == k; vals = np.abs(w[e[s, 0], e[s, 1]])
            print(f'{k}    {s.sum():<6} ' + (f'{vals.mean():.6f}  {m[s].mean():.6f}' if s.any() else '-         -'))
    elif a.view == 'neurons':
        print('id  type  x  y  z  in_E  in_I  out  in_|w|  out_|w|  w_in_sum  mean_mult_in')
        for i in _range(a.ids, len(exc)):
            inc = e[:, 0] == i; out = e[:, 1] == i
            print(f'{i}  {"E" if exc[i] else "I"}  {" ".join(f"{v:g}" for v in z["positions"][i])}  '
                  f'{np.sum(inc & exc[e[:, 1]])}  {np.sum(inc & ~exc[e[:, 1]])}  {out.sum()}  '
                  f'{np.abs(w[i]).sum():.5f}  {np.abs(w[:, i]).sum():.5f}  {z["w_in_sum"][i]:.5f}  '
                  f'{m[inc].mean() if inc.any() else 1:.4f}')
    else:
        rows = _range(a.ids, len(e))
        print('edge_id  post  pre  pair  w  mult')
        for k, j in enumerate(rows):
            if k == MAX_ROWS:
                print(f'... truncated at {MAX_ROWS} rows; request a smaller --ids range'); break
            print(f'{j}  {e[j, 0]}  {e[j, 1]}  {cls[j]}  {w[e[j, 0], e[j, 1]]:.6f}  {m[j]:.4f}')


if __name__ == '__main__':
    main()
