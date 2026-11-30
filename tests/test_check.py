import pytest

from lsm_conference.check import check_diagnosis, main
from lsm_conference.program import InvalidProgram
from test_program import program


def test_self_check_passes_and_reports(tmp_path, capsys):
    p = tmp_path / 'program.py'; p.write_text(program())
    assert main([str(p)]) == 0
    out = capsys.readouterr().out
    assert out.startswith('ok') and 'weight sha256' in out and 'seconds per view' in out


def test_self_check_reports_invalid(tmp_path, capsys):
    p = tmp_path / 'program.py'; p.write_text(program('2'))
    assert main([str(p)]) == 1
    assert capsys.readouterr().out.startswith('invalid')


@pytest.mark.parametrize('bad', [None, {'observation': 'o'},
                                 {'observation': 'o', 'component': 'c', 'intervention': 'i',
                                  'predicted_effect': {'metric': 'm', 'direction': 'more', 'min_change': 0}}])
def test_diagnosis_schema(bad):
    with pytest.raises(InvalidProgram):
        check_diagnosis(bad)
