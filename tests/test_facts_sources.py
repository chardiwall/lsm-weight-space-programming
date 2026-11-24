import re
from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_every_cited_source_file_exists():
    text = (ROOT / 'paper/pilot/FACTS.md').read_text()
    paths = set(re.findall(r'`((?:\.\./)?[\w./-]+\.(?:json|csv|md|npz))`', text))
    assert len(paths) >= 8
    missing = [p for p in paths if not (ROOT / p).exists()]
    assert not missing, missing
