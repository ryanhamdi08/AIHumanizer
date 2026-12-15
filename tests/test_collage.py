"""Collage pieces that need no LLM: skeletons, reuse rate, provenance."""

from voice.collage.bank import BankSentence, ReuseIndex, skeletonize
from voice.collage.compose import provenance


def _b(i, text):
    return BankSentence(id=f"S{i}", doc_id="d", doc_title="Essay", para=0, pos="middle", role="body",
                        text=text, skeleton="", n_words=len(text.split()))


def test_skeleton_slots_topic_words_and_keeps_function_words():
    sk = skeletonize(["I think the problem with the Supreme Court ruling is that nobody reads it."])[0]
    assert sk.startswith("I think the [N]")
    assert "Supreme" not in sk and "nobody" in sk and sk.endswith(".")


def test_reuse_rate():
    idx = ReuseIndex(["I keep coming back to the same question, honestly."])
    assert idx.reuse_rate("I keep coming back to the same question, honestly.") == 1.0
    assert idx.reuse_rate("Totally different words appear in this one sentence.") == 0.0
    half = idx.reuse_rate("I keep coming back to it. Totally different words here now.")
    assert 0.2 < half < 0.7


def test_provenance_labels():
    bank = [_b(1, "I keep coming back to the same question about gardens."),
            _b(2, "The noise is a kind of company, and I like it anyway.")]
    idx = ReuseIndex([b.text for b in bank])
    text = ("I keep coming back to the same question about gardens. "
            "The noise is a kind of company, and I like offices anyway.\n\n"
            "Quarterly revenue rose nine percent.")
    rows = provenance(text, bank, idx)
    assert [r["kind"] for r in rows] == ["verbatim", "adapted", "new"]
    assert rows[0]["source"] == "S1" and rows[1]["source"] == "S2"
    assert rows[2]["para"] == 1
