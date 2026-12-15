from voice.ingest.clean import PLACEHOLDER, find_spans, mark_spans, style_text
from voice.ingest.loaders import load_text
from voice.ingest.segment import chunk_document, paragraph_roles, split_holdout
from voice.profile.features import aggregate, analyze, mattr
from voice.schema import Document
from voice.score.style import CopyIndex, jsd

MD = """---
title: On Walking
---
# On Walking

I walk most mornings. It isn't exercise, exactly; it's closer to thinking (Smith 2020).

As Thoreau put it, "I went to the woods because I wished to live deliberately," and I go to the park.

- first item
- second item

## References

Smith, J. (2020). Walking. Press.
"""


def test_markdown_blocks_and_references():
    doc = mark_spans(load_text(MD))
    kinds = [b.kind for b in doc.blocks]
    assert doc.title == "On Walking"
    assert kinds.count("paragraph") == 2
    assert kinds.count("list") == 2
    assert kinds[-1] == "references"


def test_protected_spans():
    text = 'He said "this is a long quoted sentence" (Smith & Jones, 2020, p. 4) and [3] https://x.org.'
    kinds = sorted(s.kind for s in find_spans(text))
    assert kinds == ["citation", "citation", "quote", "url"]
    # Short scare quotes stay part of the author's voice.
    assert find_spans('a "so-called" plan') == []


def test_style_text_masks_spans():
    doc = mark_spans(load_text(MD))
    st = style_text(doc.paragraphs[0])
    assert PLACEHOLDER in st and "Smith" not in st


def test_features_counts():
    [st] = analyze(["I walk most mornings; it isn't exercise. Is it thinking? Maybe."])
    assert st.n_sents == 3
    assert st.punct["semicolon"] == 1 and st.punct["question"] == 1
    assert st.contractions == 1
    assert st.first_person == 1
    assert st.function_words["it"] == 2
    assert "i walk most" in st.ngrams
    ag = aggregate([st, st], [1.0, 0.5])
    assert abs(ag.function_words["it"] - 3.0) < 1e-9


def test_posnoise_masks_content_words():
    [st] = analyze(["The cat sat on the mat."])
    assert "the NOUN VERB on" in st.posnoise


def test_mattr_and_jsd():
    assert mattr(["a", "b", "a", "b"], 2) == 1.0
    assert jsd({"a": 1}, {"a": 1}) < 1e-9
    assert jsd({"a": 1}, {"b": 1}) > 0.9


def test_roles_chunks_holdout():
    paras = "\n\n".join(f"Paragraph {i} " + "word " * 70 for i in range(5))
    doc = load_text(paras, doc_id="d", fmt="txt")
    assert paragraph_roles(doc) == ["intro", "body", "body", "body", "conclusion"]
    chunks = chunk_document(doc)
    assert chunks[0].role == "intro" and chunks[-1].role == "conclusion"
    docs = [Document(id=str(i), blocks=doc.blocks) for i in range(10)]
    prof, hold = split_holdout(docs, 0.2)
    assert len(hold) == 3 and len(prof) == 7


def test_copy_index():
    from voice.schema import Chunk

    c = Chunk(id="x", doc_id="d", text="one two three four five six seven eight nine ten", role="body",
              formality="neutral", genre="essay", source="imported", n_words=10, position=0)
    idx = CopyIndex([c])
    assert idx.longest_copied_span("zero one two three four five six seven eight nine eleven") == 9
    assert idx.longest_copied_span("completely different words here") == 0


def test_header_lines_are_not_paragraphs():
    from voice.ingest.loaders import load_text

    doc = load_text("Ryan Example\n\nProfessor Smith\n\nHIST 101\n\n3 December 2023\n\n"
                    "This is the first real paragraph of the essay. It has sentences.", fmt="txt")
    assert len(doc.paragraphs) == 1
    assert sum(b.kind == "heading" and b.level == 0 for b in doc.blocks) >= 3
