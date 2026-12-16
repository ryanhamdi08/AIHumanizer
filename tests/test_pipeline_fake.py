"""End-to-end rewrite with a fake LLM (no API calls). Needs local models; run with -m slow.

Uses a tiny synthetic person built in a temp VOICE_HOME.
"""

import re

import pytest

from voice.generate.llm import Usage
from voice.generate.neutralize import Claim, DocumentPlan, PlanParagraph
from voice.score.meaning import ClaimCheck, ClaimVerdict

pytestmark = pytest.mark.slow

PERSON_DOCS = [
    "I keep coming back to the same question; what is a garden for? Not food, mostly. "
    "I think it is for attention. You notice things when you kneel in the dirt.\n\n"
    "My neighbor grows tomatoes. I grow mint, which grows itself; it is the lazy gardener's plant. "
    "I don't mind. A garden that does its own work leaves you free to watch it.\n\n"
    "So the garden is a place to look. That is enough, I think.",
    "Cities are loud, and I like them anyway. The noise is a kind of company; nobody is ever alone "
    "on a subway platform. I think that matters more than we admit.\n\n"
    "I lived in a small town once. It was quiet; too quiet, maybe. You heard your own thoughts "
    "all day, and they were not always good company.\n\n"
    "So I came back. The city is tiring, but it is never empty.",
] * 3


class FakeLLM:
    def __init__(self):
        self.usage = Usage()
        self.calls = []

    def structured(self, system, user, schema, step="check", variant=0, max_tokens=None):
        self.calls.append(("structured", schema.__name__))
        if schema is DocumentPlan:
            paras = re.findall(r"\[(\d+)\] (.+)", user)
            return DocumentPlan(genre="essay", tone="neutral", paragraphs=[
                PlanParagraph(index=int(i), role="body", claims=[Claim(id=f"p{i}c1", text=t)],
                              neutral_text=t, must_keep=[])
                for i, t in paras
            ])
        if schema.__name__ == "CollageOut":  # collage: one sentence per point, citing its first option
            from voice.collage.compose import CollageOut, Piece

            pieces = []
            for line in user.splitlines():
                if m := re.match(r"\s+Point (\d+): (.+)", line):
                    pieces.append(Piece(point=int(m.group(1)), sentence=m.group(2)))
                elif (m := re.match(r"\s+\[(S\d+)\]", line)) and pieces and pieces[-1].source is None:
                    pieces[-1].source = m.group(1)
            return CollageOut(sentences=pieces)
        if schema is ClaimCheck:
            n = user.count("<candidate ")
            return ClaimCheck(verdicts=[ClaimVerdict(candidate=i, missing_claim_ids=[], added_content=[])
                                        for i in range(n)])
        raise AssertionError(schema)

    def text(self, system, user, step="generate", variant=0):
        self.calls.append(("text", None))
        variant = variant % 3
        rep = re.search(r"<rewrite>\n(.+?)\n</rewrite>", user, re.S)
        if rep:  # repair: strip the AI-isms
            return rep.group(1).replace("Moreover, ", "").replace(" Furthermore — it is crucial.", "")
        section = re.search(r"wording is yours\):\n(.+?)\n\nMust-keep", user, re.S)
        if section:  # doc mode: one paragraph per "Paragraph k" group
            groups = re.split(r"Paragraph \d+ \(\w+\):\n", section.group(1))
            paras = [" ".join(line[2:] for line in g.strip().splitlines()) for g in groups if g.strip()]
            return "\n\n".join(self._style(p, variant) for p in paras)
        claims = re.search(r"wording is yours to choose\):\n(.+?)\n\n", user, re.S).group(1)
        plain = " ".join(line[2:] for line in claims.splitlines())
        return self._style(plain, variant)

    @staticmethod
    def _style(plain, variant):
        if variant == 0:
            return plain
        if variant == 1:
            return plain.replace(", and", "; and") + " I think so, anyway."
        return "Moreover, " + plain[0].lower() + plain[1:] + " Furthermore — it is crucial."


@pytest.fixture
def person(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICE_HOME", str(tmp_path))
    from voice.config import get_settings

    get_settings.cache_clear()
    from voice.ingest.clean import mark_spans
    from voice.ingest.loaders import load_text
    from voice.ingest.segment import chunk_document
    from voice.profile.build import build_profile
    from voice.retrieve.index import build_index
    from voice.store import PersonStore

    store = PersonStore("tester")
    docs = [mark_spans(load_text(t, doc_id=f"d{i}", fmt="txt").model_copy(update={"genre": "essay"}))
            for i, t in enumerate(PERSON_DOCS)]
    store.save_documents(docs)
    store.save_profile(build_profile("tester", docs))
    store.save_chunks([c for d in docs for c in chunk_document(d, min_words=10)])
    build_index("tester")
    from voice.collage.bank import build_bank

    build_bank("tester", docs)
    yield "tester"
    get_settings.cache_clear()


def test_rewrite_end_to_end(person):
    from voice.generate.compose import rewrite_document
    from voice.ingest.loaders import load_text

    doc = load_text(
        "# A Note\n\nRemote work has changed offices, and many teams now meet less often.\n\n"
        "This shift has benefits, and it has costs that are easy to miss.",
        doc_id="in",
    )
    llm = FakeLLM()
    res = rewrite_document(person, doc, n_candidates=3, llm=llm, mode="para")
    assert res.text.startswith("# A Note")
    assert len(res.paragraphs) == 2
    for p in res.paragraphs:
        assert len(p.candidates) == 3
        # The AI-flavoured variant ("Moreover ... — crucial") should not win against this person.
        assert not p.chosen.startswith("Moreover")
    print(res.report())


@pytest.mark.parametrize("mode", ["doc", "both"])
def test_rewrite_section_modes(person, mode):
    from voice.generate.compose import rewrite_document
    from voice.ingest.loaders import load_text

    doc = load_text(
        "# A Note\n\nRemote work has changed offices, and many teams now meet less often.\n\n"
        "This shift has benefits, and it has costs that are easy to miss.\n\n## Later\n\n"
        "Some teams will return to offices.",
        doc_id="in",
    )
    res = rewrite_document(person, doc, n_candidates=3, llm=FakeLLM(), mode=mode)
    assert res.text.startswith("# A Note")
    assert "## Later" in res.text
    assert len(res.paragraphs) == 2  # two sections
    assert len(res.paragraphs[0].candidates) == (4 if mode == "both" else 3)
    for p in res.paragraphs:
        assert "Moreover" not in p.chosen
    print(res.report())


def _note():
    from voice.ingest.loaders import load_text

    return load_text(
        "# A Note\n\nRemote work has changed offices, and many teams now meet less often.\n\n"
        "This shift has benefits, and it has costs that are easy to miss.",
        doc_id="in",
    )


def test_rewrite_collage_falls_back_to_doc(person, monkeypatch):
    from voice.config import get_settings
    from voice.generate.compose import rewrite_document

    monkeypatch.setenv("VOICE_COLLAGE_MIN_OWN", "1.01")  # no section can reach it
    get_settings.cache_clear()
    try:
        res = rewrite_document(person, _note(), n_candidates=2, llm=FakeLLM(), mode="collage")
    finally:
        monkeypatch.delenv("VOICE_COLLAGE_MIN_OWN")
        get_settings.cache_clear()
    assert res.paragraphs[0].unit.startswith("section (doc mode")
    assert res.text.startswith("# A Note")


def test_rewrite_collage(person, monkeypatch):
    from voice.config import get_settings
    from voice.generate.compose import rewrite_document
    from voice.ingest.loaders import load_text

    monkeypatch.setenv("VOICE_COLLAGE_MIN_OWN", "0")  # keep the collage result whatever the fake LLM wrote
    get_settings.cache_clear()

    doc = load_text(
        "# A Note\n\nRemote work has changed offices, and many teams now meet less often.\n\n"
        "This shift has benefits, and it has costs that are easy to miss.",
        doc_id="in",
    )
    res = rewrite_document(person, doc, n_candidates=2, llm=FakeLLM(), mode="collage")
    assert res.text.startswith("# A Note")
    assert len(res.paragraphs) == 1  # one section
    p = res.paragraphs[0]
    assert p.unit == "section (collage)" and p.reuse is not None
    assert len(p.candidates) == 3 and p.provenance  # two variants + the per-point mosaic
    assert "Sources" in res.sources_markdown()
    print(res.report())
