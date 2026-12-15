"""Pick, for each claim of a section, the person's sentences that could carry it.

Score = content fit (text vs claim) + shape fit (skeleton vs claim skeleton) + small bonuses for a
matching purpose (contrast, example, ...) and paragraph role; MMR keeps the options varied.
"""

from __future__ import annotations

import numpy as np

from voice.collage.bank import BankSentence, skeletonize
from voice.models import embed_semantic
from voice.trainer.purposes import purposes_in

W_TEXT, W_SKEL, W_PURPOSE, W_ROLE = 0.6, 0.4, 0.08, 0.04


class Options:
    def __init__(self, bank: list[BankSentence], text_emb: np.ndarray, skel_emb: np.ndarray):
        self.bank, self.T, self.S = bank, text_emb, skel_emb

    def for_claims(self, claims: list[str], role: str, k: int = 8, seed: int = 0,
                   mmr_lambda: float = 0.75) -> list[list[int]]:
        """Indices into the bank, k per claim."""
        if not claims or not self.bank:
            return [[] for _ in claims]
        ct = embed_semantic(claims)
        cs = embed_semantic(skeletonize(claims))
        rng = np.random.default_rng(seed)
        out = []
        for c, t, s in zip(claims, ct, cs):
            want = purposes_in(c)
            score = W_TEXT * (self.T @ t) + W_SKEL * (self.S @ s)
            score += W_PURPOSE * np.array([bool(want & set(b.purposes)) for b in self.bank])
            score += W_ROLE * np.array([b.role == role for b in self.bank])
            if seed:
                score = score + rng.normal(0, 0.02, size=len(score))
            cand = list(np.argsort(-score)[: 6 * k])
            chosen: list[int] = []
            while cand and len(chosen) < k:
                if chosen:
                    red = (self.T[cand] @ self.T[chosen].T).max(axis=1)
                    mmr = mmr_lambda * score[cand] - (1 - mmr_lambda) * red
                else:
                    mmr = score[cand]
                best = cand[int(np.argmax(mmr))]
                chosen.append(int(best))
                cand.remove(best)
            out.append(chosen)
        return out
