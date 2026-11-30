import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
from make_full_data import confirm_document, scored_document  # noqa: E402


def records(subjects=23):
    return [{'path': f'user{s:02d}_{l}/{c}.npy', 'subject': f'user{s:02d}', 'label': c}
            for s in range(1, subjects + 1) for l in ('lab', 'led') for c in range(11)]


def test_confirm_takes_four_whole_subjects_deterministically():
    rec = records()
    a, b = confirm_document(rec), confirm_document(rec)
    assert a == b and len(a['subjects']) == 4 and len(a['sha256']) == 64
    chosen = {r['path'] for r in rec if r['subject'] in a['subjects']}
    assert set(a['recordings']) == chosen and len(a['recordings']) == 4 * 22
    assert a['recordings'] == sorted(a['recordings']) and a['subjects'] == sorted(a['subjects'])


def test_scored_is_development_minus_confirmation():
    rec = records()
    c = confirm_document(rec); s = scored_document(rec, c)
    assert set(s['recordings']) == {r['path'] for r in rec} - set(c['recordings'])
    assert s['confirm_sha256'] == c['sha256'] and len(s['sha256']) == 64
