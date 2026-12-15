"""Fragment bank: every sentence the person wrote, with where it came from and its shape.

Each sentence keeps its source (document, paragraph, position) so a collage rewrite can show
where every piece came from. Its *skeleton* replaces topic words with slots ("What strikes me
about [N] is how [A] it [V]."), so a sentence can be matched to a claim by shape and function
even when its topic is different. Sentences containing quotations, citations or URLs are left
out: those words are someone else's.
"""

from __future__ import annotations

import json
import re

import numpy as np
from pydantic import BaseModel, Field

from voice.ingest.clean import find_spans
from voice.ingest.segment import paragraph_roles
from voice.schema import Document
from voice.store import PersonStore
from voice.trainer.purposes import purposes_in

MIN_WORDS, MAX_WORDS = 4, 60
_RARE_ZIPF = 4.0  # adjectives/verbs/adverbs rarer than this count as topic words
_SLOT_POS = {"NOUN": "[N]", "PROPN": "[N]", "NUM": "[N]"}
_RARE_POS = {"ADJ": "[A]", "VERB": "[V]", "ADV": "[A]"}


class BankSentence(BaseModel):
    id: str  # "S<number>", stable within one build
    doc_id: str
    doc_title: str = ""
    para: int  # paragraph index within the document
    pos: str  # first | middle | last | only (within its paragraph)
    role: str  # intro | body | conclusion
    text: str
    skeleton: str
    purposes: list[str] = Field(default_factory=list)
    n_words: int


def _bank_path(store: PersonStore):
    return store.dir / "bank.jsonl"


def skeleton(doc) -> str:
    """Slot out topic words in a parsed spaCy span/doc; keep function words and punctuation."""
    from wordfreq import zipf_frequency

    out: list[str] = []
    for t in doc:
        slot = _SLOT_POS.get(t.pos_)
        if slot is None and t.pos_ in _RARE_POS and zipf_frequency(t.text.lower(), "en") < _RARE_ZIPF:
            slot = _RARE_POS[t.pos_]
        piece = slot or t.text
        if slot and out and out[-1].strip() == slot:  # merge runs: "[N] [N]" -> "[N]"
            out[-1] = slot + t.whitespace_
            continue
        out.append(piece + t.whitespace_)
    return "".join(out).strip()


def skeletonize(texts: list[str]) -> list[str]:
    from voice.profile.features import nlp

    return [skeleton(d) for d in nlp().pipe(texts, batch_size=64)]


def bank_sentences(docs: list[Document]) -> list[BankSentence]:
    from voice.profile.features import nlp

    out: list[BankSentence] = []
    items = []  # (doc, para index, role, paragraph text)
    for d in docs:
        roles = paragraph_roles(d)
        for pi, (p, role) in enumerate(zip(d.paragraphs, roles)):
            items.append((d, pi, role, p.text))
    texts = [t for *_, t in items]
    for (d, pi, role, text), parsed in zip(items, nlp().pipe(texts, batch_size=32)):
        spans = find_spans(text)
        sents = [s for s in parsed.sents if s.text.strip()]
        for si, s in enumerate(sents):
            words = len(s.text.split())
            if not MIN_WORDS <= words <= MAX_WORDS:
                continue
            if any(sp.start < s.end_char and s.start_char < sp.end for sp in spans):
                continue
            pos = "only" if len(sents) == 1 else "first" if si == 0 else "last" if si == len(sents) - 1 else "middle"
            out.append(BankSentence(
                id=f"S{len(out) + 1}", doc_id=d.id, doc_title=d.title or d.id, para=pi, pos=pos, role=role,
                text=s.text.strip(), skeleton=skeleton(s), purposes=sorted(purposes_in(s.text)), n_words=words,
            ))
    return out


def build_bank(person: str, docs: list[Document]) -> int:
    """Build and save the bank and its text and skeleton embeddings."""
    from voice.models import embed_semantic

    store = PersonStore(person)
    bank = bank_sentences(docs)
    with open(_bank_path(store), "w") as f:
        for b in bank:
            f.write(b.model_dump_json() + "\n")
    if bank:
        store.save_embeddings("bank_text", embed_semantic([b.text for b in bank]))
        store.save_embeddings("bank_skeleton", embed_semantic([b.skeleton for b in bank]))
    return len(bank)


def load_bank(store: PersonStore) -> tuple[list[BankSentence], np.ndarray | None, np.ndarray | None]:
    p = _bank_path(store)
    if not p.exists():
        return [], None, None
    bank = [BankSentence.model_validate(json.loads(line)) for line in p.read_text().splitlines() if line.strip()]
    return bank, store.load_embeddings("bank_text"), store.load_embeddings("bank_skeleton")


_TOK = re.compile(r"\w+|[^\w\s]")


def toks(text: str) -> list[str]:
    return _TOK.findall(text.lower())


class ReuseIndex:
    """Which parts of a text are the person's own words: n-gram lookup over the bank."""

    def __init__(self, texts: list[str], n: int = 4):
        self.n = n
        self.grams: dict[tuple, set[int]] = {}
        for i, t in enumerate(texts):
            tk = toks(t)
            for j in range(len(tk) - n + 1):
                self.grams.setdefault(tuple(tk[j : j + n]), set()).add(i)

    def covered(self, text: str) -> list[bool]:
        tk = toks(text)
        cov = [False] * len(tk)
        for j in range(len(tk) - self.n + 1):
            if tuple(tk[j : j + self.n]) in self.grams:
                for k in range(j, j + self.n):
                    cov[k] = True
        return cov

    def reuse_rate(self, text: str) -> float:
        """Share of tokens inside a run of n+ tokens that also occurs in the person's writing."""
        cov = self.covered(text)
        return sum(cov) / len(cov) if cov else 0.0

    def sources(self, text: str) -> set[int]:
        """Bank entries sharing at least one n-gram with the text."""
        tk = toks(text)
        out: set[int] = set()
        for j in range(len(tk) - self.n + 1):
            out |= self.grams.get(tuple(tk[j : j + self.n]), set())
        return out
