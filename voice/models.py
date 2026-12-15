"""Lazy loaders for local models (downloaded from Hugging Face on first use).

- StyleDistance (MIT): style embeddings, used for retrieval and reranking.
- MiniLM (Apache-2.0): semantic embeddings, used to down-weight topic overlap.
- DeBERTa-v3 NLI cross-encoder (Apache-2.0): meaning-preservation gate.
"""

from __future__ import annotations

import threading
from functools import lru_cache

import numpy as np

from voice.config import get_settings


# Local models are shared by threads (parallel candidates, parallel eval items); MPS inference is
# not thread-safe, so every load and forward pass holds this lock. API calls run outside it.
MODEL_LOCK = threading.RLock()


def _device() -> str:
    import torch

    want = get_settings().device
    if want == "mps" and not torch.backends.mps.is_available():
        return "cpu"
    return want


@lru_cache(maxsize=1)
def style_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(get_settings().style_model, device=_device())


@lru_cache(maxsize=1)
def semantic_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(get_settings().semantic_model, device=_device())


@lru_cache(maxsize=1)
def nli_model():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(get_settings().nli_model, device=_device())


def embed_style(texts: list[str], batch_size: int = 32) -> np.ndarray:
    with MODEL_LOCK:
        return style_model().encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                    show_progress_bar=len(texts) > 200)


def embed_semantic(texts: list[str], batch_size: int = 64) -> np.ndarray:
    with MODEL_LOCK:
        return semantic_model().encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                       show_progress_bar=len(texts) > 200)


def nli_entailment(premises: list[str], hypotheses: list[str]) -> np.ndarray:
    """P(entailment) for each (premise, hypothesis) pair."""
    with MODEL_LOCK:
        model = nli_model()
        logits = model.predict(list(zip(premises, hypotheses)), apply_softmax=True, show_progress_bar=False)
    labels = {v.lower(): int(k) for k, v in model.model.config.id2label.items()}
    return np.asarray(logits)[:, labels["entailment"]]
