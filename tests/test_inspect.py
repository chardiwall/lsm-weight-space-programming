import builtins
from pathlib import Path

import numpy as np
from lsm_conference.inspect import MAX_ROWS, main, save_inspection_graph
from lsm_conference.records import Graph
from lsm_conference.reservoir import edge_table

EXPECTED_SUMMARY = """neurons 4 (E 3, I 1); edges 4; clip [0.5, 2]
pair  edges  mean_|w|  mean_mult
EE    2      0.400000  1.250000
EI    1      0.400000  1.000000
IE    1      0.500000  1.000000
II    0      -         -"""




def graph4():
    exc = np.array([True, True, False, True]); w = np.zeros((4, 4))
    w[1, 0] = .2; w[3, 1] = .4; w[2, 0] = .4; w[0, 2] = -.5   # EE, EE, EI (0->2), IE (2->0)
    return Graph(np.ones((4, 2)), w, exc)


def test_summary_matches_stored_output(tmp_path, capsys):
    g = graph4(); e = edge_table(g); cum = np.ones(len(e)); cum[list(map(tuple, e)).index((3, 1))] = 1.5
    p = tmp_path / 'graph.npz'; save_inspection_graph(p, g, e, cum, np.zeros((4, 3)))
    main([str(p), 'summary'])
    assert capsys.readouterr().out.strip() == EXPECTED_SUMMARY


def test_edge_rows_are_capped(tmp_path, capsys):
    n = 60; rng = np.random.default_rng(0); exc = np.arange(n) < 48
    w = (rng.random((n, n)) < .5) * rng.uniform(.1, 1, (n, n)) * np.where(exc, 1, -1)[None]; np.fill_diagonal(w, 0)
    g = Graph(np.ones((n, 2)), w, exc); e = edge_table(g); assert len(e) > MAX_ROWS
    p = tmp_path / 'g.npz'; save_inspection_graph(p, g, e, np.ones(len(e)), np.zeros((n, 3)))
    main([str(p), 'edges', '--ids', f'0:{len(e)}'])
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == MAX_ROWS + 2 and 'truncated' in lines[-1]


def test_inspection_never_opens_dataset(tmp_path, monkeypatch, capsys):
    g = graph4(); e = edge_table(g); p = tmp_path / 'graph.npz'
    save_inspection_graph(p, g, e, np.ones(len(e)), np.zeros((4, 3)))
    opened = []; real = builtins.open
    monkeypatch.setattr(builtins, 'open', lambda f, *a, **k: opened.append(str(f)) or real(f, *a, **k))
    monkeypatch.setenv('DVS_ROOT', str(tmp_path / 'dvs'))
    for cmd in (['summary'], ['neurons', '--ids', '0:4'], ['edges', '--ids', '0:2']):
        main([str(p)] + cmd)
    assert all(Path(f) == p for f in opened)
