"""LUAR-MUD authorship embeddings (Rivera-Soto et al.), used as the evaluation judge and for the
user-facing `voice score` diagnostic. Never used to choose candidates during a rewrite.

LUAR-MUD (Apache-2.0) ships custom model code on Hugging Face, so loading it needs
trust_remote_code. The revision is pinned so that code cannot change underneath us.
"""

from __future__ import annotations

import re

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


def normalize_ws(text: str) -> str:
    """Collapse runs of spaces/tabs and blank lines. Whitespace is mostly an artifact of how a text
    was stored (the blog corpus turned paragraph breaks into runs of spaces; .docx export adds its
    own), and LUAR otherwise rewards copying it."""
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    return re.sub(r" ?\n[ \n]*", "\n", text).strip()


def _pieces(texts: list[str], tok, max_tokens: int = MAX_TOKENS) -> list[str]:
    """Split long texts into <= max_tokens pieces (LUAR's per-document limit)."""
    out = []
    for t in map(normalize_ws, texts):
        ids = tok(t, add_special_tokens=False)["input_ids"]
        for i in range(0, max(1, len(ids)), max_tokens - 2):
            out.append(tok.decode(ids[i : i + max_tokens - 2]))
    return out


def luar_embed(episodes: list[list[str]], batch: int = 8) -> np.ndarray:
    """One 512-d vector per episode (a list of texts by one author). Each episode is cut into
    512-token pieces and padded/truncated to EPISODE pieces (repeating pieces if short)."""

    from voice.models import MODEL_LOCK

    with MODEL_LOCK:
        return _luar_embed(episodes, batch)


def _luar_embed(episodes: list[list[str]], batch: int) -> np.ndarray:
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
