from voice.generate.compose import _clean_output, _sections, _split_long
from voice.ingest.loaders import load_text


def test_sections_split_at_non_paragraph_blocks():
    doc = load_text("# T\n\nOne two three four.\n\nFive six seven.\n\n## H\n\nEight nine ten.", doc_id="x")
    assert _sections(doc) == [[0, 1], [2]]


def test_split_long_runs():
    assert _split_long([[0, 1, 2, 3, 4, 5, 6, 7]], [200] * 8, 650) == [[0, 1, 2], [3, 4, 5], [6, 7]]
    assert _split_long([[0, 1], [2]], [100, 100, 900], 650) == [[0, 1], [2]]


def test_clean_output_strips_wrappers():
    assert _clean_output("```\nHello there.\n```") == "Hello there."
    assert _clean_output("<rewrite>Hello.</rewrite>") == "Hello."
