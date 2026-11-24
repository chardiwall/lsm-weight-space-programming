import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
from run_test import main  # noqa: E402


def test_refuses_before_unlock(tmp_path):
    (tmp_path / 'DVSGesture/ibmGestureTest/user24_led').mkdir(parents=True)
    with pytest.raises(RuntimeError, match='test release sealed'):
        main(['--dvs-root', str(tmp_path), '--repo', str(Path(__file__).parents[1]), '--run-root', str(tmp_path),
              '--dev-cache', str(tmp_path / 'none.npz'), '--out', str(tmp_path / 'out')])
    assert not (tmp_path / 'out').exists()
