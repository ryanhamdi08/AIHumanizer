"""Paragraph roles, register labels, retrieval chunks, and the time-based holdout split (§3.3-3.4)."""

from __future__ import annotations

import re

from voice.ingest.clean import PLACEHOLDER, style_text
from voice.schema import Chunk, Document, Register, Role

_CONTRACTION = re.compile(r"\b\w+'(?:t|s|re|ve|ll|d|m)\b", re.I)
_SECOND_PERSON = re.compile(r"\b(you|your|yours|you're)\b", re.I)


def paragraph_roles(doc: Document) -> list[Role]:
    """Explicit roles win (trainer answers); otherwise position: first paragraph is the intro,
    last is the conclusion (documents of 3+ paragraphs)."""
    paras = doc.paragraphs
    n = len(paras)
    pos: list[Role] = ["body"] * n if n < 3 else ["intro"] + ["body"] * (n - 2) + ["conclusion"]
    return [p.role or r for p, r in zip(paras, pos)]


def register_of(text: str) -> Register:
    words = text.split()
    if not words:
        return "neutral"
    n = len(words)
    contractions = len(_CONTRACTION.findall(text)) / n * 100
    second = len(_SECOND_PERSON.findall(text)) / n * 100
    exclaim = text.count("!") / n * 100
    sents = max(1, len(re.findall(r"[.!?]+(\s|$)", text)))
    mean_len = n / sents
    casual = contractions * 1.0 + second * 0.5 + exclaim * 2.0 + (mean_len < 12) * 1.0
    if casual >= 3.0:
        return "casual"
    if contractions < 0.3 and mean_len >= 20:
        return "formal"
    return "neutral"


def chunk_document(doc: Document, min_words: int = 60, max_words: int = 250) -> list[Chunk]:
    """Paragraph chunks; short paragraphs merge with the next, long ones split at sentences."""
    paras = doc.paragraphs
    roles = paragraph_roles(doc)
    chunks: list[Chunk] = []
    buf: list[str] = []
    buf_role: Role = "body"
    buf_pos = 0

    def emit(text: str, role: Role, pos: int) -> None:
        clean = text.replace(PLACEHOLDER, "").strip()
        if not clean:
            return
        chunks.append(
            Chunk(
                id=f"{doc.id}:{len(chunks)}",
                doc_id=doc.id,
                text=text,
                role=role,
                formality=register_of(text),
                genre=doc.genre,
                source=doc.source,
                n_words=len(text.split()),
                position=pos,
            )
        )

    for i, (p, role) in enumerate(zip(paras, roles)):
        text = p.text
        if not buf:
            buf_role, buf_pos = role, i
        buf.append(text)
        joined = "\n\n".join(buf)
        n = len(joined.split())
        # Do not merge across role boundaries (an intro and a body paragraph stay separate).
        next_role = roles[i + 1] if i + 1 < len(roles) else None
        if n >= min_words or next_role != role:
            if n > max_words:
                for piece in _split_sentences(joined, max_words):
                    emit(piece, buf_role, buf_pos)
            else:
                emit(joined, buf_role, buf_pos)
            buf = []
    if buf:
        emit("\n\n".join(buf), buf_role, buf_pos)
    return chunks


def _split_sentences(text: str, max_words: int) -> list[str]:
    sents = re.split(r"(?<=[.!?])\s+(?=[A-Z“\"(])", text)
    out, cur = [], []
    for s in sents:
        if cur and len(" ".join(cur + [s]).split()) > max_words:
            out.append(" ".join(cur))
            cur = []
        cur.append(s)
    if cur:
        out.append(" ".join(cur))
    return out


def split_holdout(docs: list[Document], fraction: float = 0.2, min_holdout: int | None = None,
                  min_profile: int = 3) -> tuple[list[Document], list[Document]]:
    """Latest `fraction` of imported documents become the held-out set (never used for profiling).

    Elicited documents always stay in the profile set. Returns (profile_docs, holdout_docs).
    """
    imported = [d for d in docs if d.source == "imported"]
    elicited = [d for d in docs if d.source != "imported"]
    imported.sort(key=lambda d: d.timestamp.timestamp() if d.timestamp else 0)
    if fraction <= 0:
        return imported + elicited, []
    if min_holdout is None:  # small corpora: keep almost everything for the profile
        min_holdout = 1 if len(imported) < 10 else 3
    n_hold = max(min_holdout, round(len(imported) * fraction))
    if len(imported) - n_hold < min_profile:
        n_hold = max(0, len(imported) - min_profile)
    cut = len(imported) - n_hold
    return imported[:cut] + elicited, imported[cut:]


def style_paragraphs(doc: Document) -> list[str]:
    """Paragraph texts with protected spans masked, for feature extraction."""
    return [style_text(p) for p in doc.paragraphs]
