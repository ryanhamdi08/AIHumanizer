"""Rebuild a person's profile, chunks and (optionally) index from their stored documents."""

from __future__ import annotations

from dataclasses import dataclass

from voice.config import get_settings
from voice.ingest.segment import chunk_document, split_holdout
from voice.profile.build import build_profile
from voice.schema import StyleProfile
from voice.store import PersonStore


@dataclass
class RebuildResult:
    profile: StyleProfile
    n_profile_docs: int
    n_holdout: int
    n_chunks: int


def rebuild(person: str, holdout: bool | None = None, index: bool = False) -> RebuildResult:
    """`holdout=None` reuses the choice from the last `voice profile` run (default: hold out)."""
    store = PersonStore(person)
    docs = store.load_documents()
    if not docs:
        raise ValueError(f"No documents for '{person}'. Run `voice ingest {person} <files>` first.")
    if holdout is None:
        holdout = store.load_meta().get("holdout", True)
    store.save_meta(holdout=holdout)
    prof_docs, hold = split_holdout(docs, get_settings().holdout_fraction if holdout else 0.0)
    store.save_holdout_ids([d.id for d in hold])
    prof = build_profile(person, prof_docs)
    store.save_profile(prof)
    # Short trainer answers make poor exemplars on their own; keep them out of retrieval chunks
    # unless they are a real paragraph.
    chunks = [c for d in prof_docs for c in chunk_document(d) if d.source == "imported" or c.n_words >= 40]
    store.save_chunks(chunks)
    if index:
        from voice.retrieve.index import build_index

        build_index(person)
    return RebuildResult(prof, len(prof_docs), len(hold), len(chunks))
