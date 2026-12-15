"""Choose exemplar paragraphs for a target paragraph (§3.7 retrieval policy).

Wang et al. (2025) found topic-similar exemplars hurt imitation, so we select by role and register,
prefer typical-sounding chunks (close to the style centroid), keep them diverse, and down-weight
semantic overlap with the input.
"""

from __future__ import annotations

import numpy as np

from voice.schema import Chunk, Role


class Retriever:
    def __init__(self, chunks: list[Chunk], style: np.ndarray, semantic: np.ndarray):
        self.chunks = chunks
        self.style = style
        self.semantic = semantic
        c = style.mean(axis=0)
        self.centroid = c / (np.linalg.norm(c) + 1e-9)
        self.typicality = style @ self.centroid

    @classmethod
    def load(cls, store) -> Retriever:
        style = store.load_embeddings("style")
        semantic = store.load_embeddings("semantic")
        chunks = store.load_chunks()
        if style is None or semantic is None or len(chunks) != len(style):
            raise FileNotFoundError(f"Index missing or stale for '{store.person}'. Run `voice index {store.person}`.")
        return cls(chunks, style, semantic)

    def select(
        self,
        role: Role,
        query_semantic: np.ndarray | None = None,
        k: int = 5,
        seed: int = 0,
        topic_penalty: float = 0.5,
        mmr_lambda: float = 0.7,
        exclude: set[int] | None = None,
    ) -> list[Chunk]:
        """Pick k chunks. Different seeds give different (but still good) exemplar sets."""
        n = len(self.chunks)
        exclude = exclude or set()
        rng = np.random.default_rng(seed)
        role_match = np.array([c.role == role for c in self.chunks], dtype=float)
        base = self.typicality.copy()
        base += 0.15 * role_match
        if query_semantic is not None:
            base -= topic_penalty * np.clip(self.semantic @ query_semantic, 0, None)
        # Small jitter so prompt variants see different exemplar sets.
        base += rng.normal(0, 0.02, size=n) if seed else 0
        # Prefer chunks of a useful length.
        lens = np.array([c.n_words for c in self.chunks])
        base -= 0.1 * ((lens < 40) | (lens > 300))

        chosen: list[int] = []
        cand = [i for i in range(n) if i not in exclude]
        while cand and len(chosen) < k:
            if chosen:
                sim = self.style[cand] @ self.style[chosen].T
                score = mmr_lambda * base[cand] - (1 - mmr_lambda) * sim.max(axis=1)
            else:
                score = base[cand]
            best = cand[int(np.argmax(score))]
            chosen.append(best)
            cand.remove(best)
        return [self.chunks[i] for i in chosen]
