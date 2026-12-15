"""Evaluation judges (PLAN.md §6.3). LUAR is the primary judge and is never used for reranking.

LUAR-MUD (Apache-2.0) ships custom model code on Hugging Face, so loading it needs
trust_remote_code. The revision is pinned so that code cannot change underneath us.
"""

from __future__ import annotations

import numpy as np

from voice.luar import EPISODE, LUAR_REPO, LUAR_REVISION, MAX_TOKENS, luar_embed  # noqa: F401  (re-export)


def style_distance_embed(texts: list[str]) -> np.ndarray:
    from voice.models import embed_style

    return embed_style(texts)


def eer_threshold(same: np.ndarray, diff: np.ndarray) -> tuple[float, float]:
    """Threshold where false-accept rate equals false-reject rate. Returns (threshold, EER)."""
    scores = np.concatenate([same, diff])
    best_t, best_gap, best_eer = 0.0, 9.0, 1.0
    for t in np.unique(scores):
        frr = float((same < t).mean())
        far = float((diff >= t).mean())
        if abs(frr - far) < best_gap:
            best_t, best_gap, best_eer = float(t), abs(frr - far), (frr + far) / 2
    return best_t, best_eer


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score of a random positive > score of a random negative)."""
    pos, neg = np.asarray(pos), np.asarray(neg)
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


def profile_feature_scores(reference_texts: list[str], queries: list[str]) -> dict[str, np.ndarray]:
    """Score queries against a profile built from reference texts using the reranker's own
    feature terms (higher = more similar). Used to check which terms carry author signal."""
    from voice.ingest.clean import find_spans
    from voice.ingest.loaders import load_text
    from voice.profile.build import build_profile
    from voice.schema import Document
    from voice.score.style import StyleScorer

    docs: list[Document] = []
    for i, t in enumerate(reference_texts):
        d = load_text(t, doc_id=f"r{i}", fmt="txt")
        blocks = [b.model_copy(update={"kind": "paragraph", "spans": find_spans(b.text)}) for b in d.blocks]
        docs.append(d.model_copy(update={"blocks": blocks}))
    prof = build_profile("ref", docs)
    scorer = StyleScorer(prof, [], None)
    sc = scorer.score(queries)
    return {
        "neg_fw_jsd": -np.array([x.fw_jsd for x in sc]),
        "neg_posnoise_jsd": -np.array([x.posnoise_jsd for x in sc]),
        "ngram_coverage": np.array([x.ngram_coverage for x in sc]),
        "neg_punct_gap": -np.array([x.punct_gap for x in sc]),
        "neg_ttr_gap": -np.array([x.ttr_gap for x in sc]),
    }
