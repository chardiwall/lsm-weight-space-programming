import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
from pilot_representation import verdict  # noqa: E402


def test_verdict_rule():
    assert verdict(False, False, True, True) == 'compression'
    assert verdict(True, True, True, False) == 'readout limit'
    assert verdict(True, False, False, True) == 'readout limit'
    assert verdict(True, True, False, False) == 'unresolved'
    assert verdict(False, True, True, True) == 'unresolved'
