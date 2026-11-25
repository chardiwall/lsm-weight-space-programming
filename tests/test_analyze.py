import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
from analyze import main  # noqa: E402


def test_analyze_on_synthetic_predictions(tmp_path):
    rng = np.random.default_rng(0); p = tmp_path / 'pred.csv'
    with open(p, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['recording', 'subject', 'label', 'seed', 'arm', 'prediction'])
        for seed in (1, 2, 3):
            for r in range(60):
                lab = r % 11
                for arm, acc in (('O', .5), ('T', .55), ('C', .56), ('R', .55), ('H', .57), ('L', .75)):
                    w.writerow([f'u{r // 10}/{r}.npy', f'user{24 + r // 10}', lab, seed, arm,
                                lab if rng.random() < acc else (lab + 1) % 11])
    main(str(p), str(tmp_path / 'a.json'))
    d = json.loads((tmp_path / 'a.json').read_text())
    assert d['recordings'] == 60 and d['verdict'] == 'success' and d['primary_L_minus_T']['estimate'] > 10
    assert set(d['secondary']) == {'L-C', 'L-H', 'L-R'}


def test_incomplete_predictions_cannot_produce_a_verdict(tmp_path):
    import pytest

    p = tmp_path / 'pred.csv'
    p.write_text('recording,subject,label,seed,arm,prediction\n' +
                 ''.join(f'r,u,0,1,{arm},0\n' for arm in ('O', 'T', 'C', 'L')))
    out = tmp_path / 'report.json'
    with pytest.raises(ValueError, match='incomplete'):
        main(p, out)
    assert not out.exists()
