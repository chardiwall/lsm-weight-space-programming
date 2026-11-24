import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from pilot_figures import main  # noqa: E402


def test_figures_written_and_nontrivial(tmp_path):
    main(ROOT / 'paper/pilot', tmp_path)
    for name in ('trajectory', 'confirmation', 'probes', 'spectrum'):
        for ext in ('pdf', 'png'):
            assert (tmp_path / f'{name}.{ext}').stat().st_size > 5000, name
