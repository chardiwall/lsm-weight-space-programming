import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
from pilot_tables import pilot_tables  # noqa: E402


def fake_root(tmp):
    p3 = tmp / 'results/dvsgesture-wsp-phase3'
    p3.mkdir(parents=True)
    paths = [f'DVSGesture/ibmGestureTrain/user{s:02d}_led/{r}.npy' for s in (1, 2, 14, 22) for r in range(3)]
    labels = [r for s in range(4) for r in range(3)]
    preds = {'A0': labels[:], 'A1': labels[:], 'A2': labels[:]}
    preds['A1'][0] = 9; preds['A1'][1] = 9          # A1 wrong on two user01 clips
    preds['A2'][5] = 9                              # A2 wrong on one user02 clip
    preds['A0'][11] = 9
    summary = {}
    for a, ev in zip(preds, (0, 3, 3)):
        c = sum(p == l for p, l in zip(preds[a], labels))
        json.dump({'labels': labels, 'predictions': preds[a], 'correct': c, 'total': 12},
                  open(p3 / f'confirmation-{a}.json', 'w'))
        summary[a] = {'selection_accuracy': .5, 'correct': c, 'total': 12, 'evaluations_used': ev,
                      'search_evaluation_wall_s': 3600.0 * ev, 'spike_rate_hz': None if a == 'A0' else 50.0}
    json.dump(summary, open(p3 / 'summary.json', 'w'))
    json.dump({'confirmation_paths': paths}, open(p3 / 'manifest.json', 'w'))
    return tmp


def rows(path):
    return list(csv.DictReader(open(path)))


def test_fake_pilot_tables(tmp_path):
    out = tmp_path / 'out'
    pilot_tables(fake_root(tmp_path / 'root'), out)
    arms = {r['arm']: r for r in rows(out / 'arms.csv')}
    assert [arms[a]['confirmation_correct'] for a in ('A0', 'A1', 'A2')] == ['11', '10', '11']
    assert arms['A1']['gpu_hours'] == '3.0'
    subj = rows(out / 'per_subject.csv')
    for a in ('A0', 'A1', 'A2'):
        assert sorted(r['subject'] for r in subj if r['arm'] == a) == ['user01', 'user02', 'user14', 'user22']
    a1_user01 = next(r for r in subj if r['arm'] == 'A1' and r['subject'] == 'user01')
    assert a1_user01['correct'] == '1' and a1_user01['total'] == '3'
    paired = {r['comparison']: r for r in rows(out / 'paired.csv')}
    assert (paired['A2-A1']['only_first'], paired['A2-A1']['only_second']) == ('2', '1')
    assert (paired['A2-A0']['only_first'], paired['A2-A0']['only_second']) == ('1', '1')
