"""Build the retrieval index: style and semantic embeddings for each chunk (§3.7)."""

from __future__ import annotations

import numpy as np

from voice.ingest.clean import PLACEHOLDER
from voice.models import embed_semantic, embed_style
from voice.store import PersonStore


def chunk_text_for_embedding(text: str) -> str:
    return text.replace(PLACEHOLDER, "").replace("  ", " ")


def build_index(person: str) -> int:
    store = PersonStore(person)
    chunks = store.load_chunks()
    if not chunks:
        raise ValueError(f"No chunks for '{person}'. Run `voice profile {person}` first.")
    texts = [chunk_text_for_embedding(c.text) for c in chunks]
    style = embed_style(texts)
    store.save_embeddings("style", style)
    store.save_embeddings("semantic", embed_semantic(texts))
    store.save_embeddings("style_centroid", style.mean(axis=0, keepdims=True))
    return len(chunks)


def style_centroid(store: PersonStore) -> np.ndarray:
    c = store.load_embeddings("style_centroid")
    if c is None:
        raise FileNotFoundError(f"No index for '{store.person}'. Run `voice index {store.person}`.")
    v = c[0]
    return v / (np.linalg.norm(v) + 1e-9)
