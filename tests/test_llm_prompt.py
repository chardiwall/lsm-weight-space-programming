from pathlib import Path


def test_prompt_renders_without_hints():
    text = (Path(__file__).parents[1] / 'protocol/llm-prompt.md').read_text()
    out = text.format(index=1, budget=50, remaining=50, incumbent_cv=.5, start_cv=.5)
    assert 'evaluation 1 of 50' in out and '"ops"' in out and '{' in out
    for hint in ('increase', 'decrease', 'stronger', 'weaker', 'should'):
        assert hint not in out.lower()
