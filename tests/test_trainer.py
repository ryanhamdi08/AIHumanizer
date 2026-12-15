import pytest

from voice.ingest.loaders import load_text
from voice.trainer.gaps import find_gaps
from voice.trainer.prompts import fill_prompts, plan_slots
from voice.trainer.purposes import count_purposes, purposes_in
from voice.trainer.session import read_answer, run_session, summary_lines


def test_purpose_cues():
    assert "concession" in purposes_in("Admittedly, the plan has merits.")
    assert "counterargument" in purposes_in("Critics say the plan is too expensive.")
    assert "example" in purposes_in("For example, buses run late.")
    assert "rhetorical_question" in purposes_in("Why does this matter?")
    assert purposes_in("The bus was late today.") == set()
    c = count_purposes(["However, it rained. For instance, the streets flooded. But we went anyway."])
    assert c["contrast"] == 2 and c["example"] == 1


def _doc(text, i=0):
    return load_text(text, doc_id=f"d{i}", fmt="txt").model_copy(update={"genre": "essay"})


def test_find_gaps_ranks_missing_moves():
    docs = [_doc("I walked to school. It was cold. The bus was late.\n\nI think buses should run more often. "
                 "However, money is tight.\n\nSo that is my view.", i) for i in range(2)]
    gaps = find_gaps(docs)
    names = [g.name for g in gaps]
    assert "counterargument" in names and "example" in names
    assert "hedge" not in names or next(g for g in gaps if g.name == "hedge").have < 3
    assert any(g.kind == "volume" for g in gaps)  # tiny corpus
    assert gaps == sorted(gaps, key=lambda g: -g.priority)


def test_plan_and_offline_prompts():
    docs = [_doc("Short text. Nothing much here.\n\nAnother paragraph.\n\nThe end, really.")]
    slots = plan_slots(find_gaps(docs), 8, seed=1)
    assert len(slots) == 8 and slots[-1] == ("free", "free_writing")
    prompts = fill_prompts(slots, [], llm=None)
    assert all(p.instruction for p in prompts)
    assert all(p.neutral for p in prompts if p.type == "rephrase")


def test_read_answer():
    it = iter(["line one", "line two", ""])
    assert read_answer(lambda _: next(it)) == "line one\nline two"
    assert read_answer(lambda _: "s") == ""
    assert read_answer(lambda _: "q") is None
    assert read_answer(lambda _: "b", allow_pick=True) == "b"


@pytest.fixture
def person(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICE_HOME", str(tmp_path))
    from voice.config import get_settings

    get_settings.cache_clear()
    from voice.ingest.clean import mark_spans
    from voice.profile.rebuild import rebuild
    from voice.store import PersonStore

    store = PersonStore("t")
    store.save_documents([mark_spans(_doc(
        "My Essay\n\nI like cities. They are loud and busy, and I like that.\n\n"
        "The subway is the best part. It is fast and cheap.\n\nThat is why I live here.", i)) for i in range(4)])
    rebuild("t", holdout=False)
    yield "t"
    get_settings.cache_clear()


def test_session_offline_saves_everything(person):
    from voice.store import PersonStore

    # Answer each prompt with one line (or 'a' for picks), then stop with 'q' after 5 prompts.
    script = []
    for _ in range(5):
        script += ["a) mostly, it's shorter", "Honestly, I'd put it differently - but that's the gist.", ""]
    script += ["q"]
    state = {"i": 0, "shown": []}

    def ask(_prompt):
        v = script[state["i"]]
        state["i"] += 1
        return v

    res = run_session(person, n=8, llm=None, ask=ask, say=state["shown"].append, seed=3)
    store = PersonStore(person)
    elicited = [d for d in store.load_documents() if d.source == "elicited"]
    assert res.answered >= 4
    assert len(elicited) + res.preferences == res.answered
    assert len(store.load_pairs()) == res.pairs
    assert store.profile_path.exists()
    assert any("gap" in line or "Answered" in line for line in summary_lines(res))
