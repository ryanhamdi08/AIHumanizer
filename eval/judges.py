"""Evaluation judges (PLAN.md §6.3). LUAR is the primary judge and is never used for reranking.

LUAR-MUD (Apache-2.0) ships custom model code on Hugging Face, so loading it needs
trust_remote_code. The revision is pinned so that code cannot change underneath us.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

LUAR_REPO = "rrivera1849/LUAR-MUD"
LUAR_REVISION = "f1db50251805ed69b43cf4f72ea2f0e231f36a1c"  # model.py reviewed 2026-12-14: no I/O or network calls
MAX_TOKENS = 512
EPISODE = 16


@lru_cache(maxsize=1)
def _luar():
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(LUAR_REPO, revision=LUAR_REVISION, trust_remote_code=True)
    model = AutoModel.from_pretrained(LUAR_REPO, revision=LUAR_REVISION, trust_remote_code=True)
    model.eval()
    # LUAR's pooling code calls tensor.type(<string>), which fails on MPS; run it on CPU.
    torch.set_num_threads(max(1, torch.get_num_threads()))
    return tok, model.to("cpu"), "cpu"


def _pieces(texts: list[str], tok, max_tokens: int = MAX_TOKENS) -> list[str]:
    """Split long texts into <= max_tokens pieces (LUAR's per-document limit)."""
    out = []
    for t in texts:
        ids = tok(t, add_special_tokens=False)["input_ids"]
        for i in range(0, max(1, len(ids)), max_tokens - 2):
            out.append(tok.decode(ids[i : i + max_tokens - 2]))
    return out


def luar_embed(episodes: list[list[str]], batch: int = 8) -> np.ndarray:
    """One 512-d vector per episode (a list of texts by one author). Each episode is cut into
    512-token pieces and padded/truncated to EPISODE pieces (repeating pieces if short)."""
    import torch

    tok, model, device = _luar()
    vecs = []
    for b in range(0, len(episodes), batch):
        group = []
        for ep in episodes[b : b + batch]:
            pieces = _pieces(ep, tok)[:EPISODE] or [""]
            while len(pieces) < EPISODE:
                pieces = pieces + pieces[: EPISODE - len(pieces)]
            group.extend(pieces)
        enc = tok(group, max_length=MAX_TOKENS, padding="max_length", truncation=True, return_tensors="pt")
        n = len(group) // EPISODE
        enc = {k: v.reshape(n, EPISODE, -1).to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
        with torch.no_grad():
            out = model(**enc)
        v = out.detach().float().cpu().numpy()
        vecs.append(v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9))
    return np.concatenate(vecs)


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
