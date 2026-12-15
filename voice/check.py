"""`voice score`: how much does a text sound like this person?

Two views:
  - LUAR authorship similarity of the text to the person's writing, next to the same number for
    each of their own documents (each scored against the rest). Their own documents set the
    scale, so no threshold from another genre is needed.
  - The style terms the rewriter uses (punctuation, function words, sentence-length spread,
    overused habitual phrases), with the biggest gaps spelled out.

This is a diagnostic only: the rewriter never uses LUAR to choose candidates, so it stays an
independent check.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np

from voice.schema import Document
from voice.store import PersonStore

REF_WORDS_PER_DOC = 450  # so the 16-piece LUAR episode samples many documents, not just the first


@dataclass
class ScoreReport:
    luar: float
    own: list[tuple[str, float]]  # (document title or id, score against the rest)
    style: dict
    tips: list[str] = field(default_factory=list)

    @property
    def percentile(self) -> float:
        """Share of the person's own documents that score at or below this text."""
        if not self.own:
            return float("nan")
        return float(np.mean([s <= self.luar for _, s in self.own]))

    def lines(self) -> list[str]:
        out = []
        if self.own:
            vals = sorted(s for _, s in self.own)
            out.append(f"Authorship similarity (LUAR): {self.luar:.3f}")
            out.append(f"Your own documents, each against the rest: {vals[0]:.3f} to {vals[-1]:.3f} "
                       f"(median {np.median(vals):.3f})")
            p = self.percentile
            if p == 0:
                verdict = "lower than every one of your own documents: it does not read like you yet"
            elif p < 0.25:
                verdict = "at the low end of your own range"
            elif p < 0.75:
                verdict = "inside your normal range"
            else:
                verdict = "at the high end of your own range"
            out.append(f"  -> {verdict} (above {p:.0%} of your documents)")
        else:
            out.append(f"Authorship similarity (LUAR): {self.luar:.3f} (need 3+ documents for a comparison)")
        s = self.style
        out.append(f"Style terms: fw JSD {s['fw_jsd']:.3f} | punct gap {s['punct_gap']:.2f} | "
                   f"sentence-spread gap {s['sent_sd_gap']:.2f} | habitual 2-3-grams {s['ngram_coverage']:.2f}")
        for t in self.tips:
            out.append(f"  - {t}")
        return out


def _ref_text(doc: Document, max_words: int = REF_WORDS_PER_DOC) -> str:
    words = " ".join(p.text for p in doc.paragraphs).split()
    return " ".join(words[:max_words])


def score_text(person: str, text: str, seed: int = 0) -> ScoreReport:
    from voice.ingest.clean import mask_spans
    from voice.luar import luar_embed
    from voice.profile.features import analyze
    from voice.retrieve.index import style_centroid
    from voice.score.style import StyleScorer

    store = PersonStore(person)
    docs = [d for d in store.load_documents() if d.source == "imported" and d.n_words >= 100]
    if not docs:
        raise ValueError(f"No imported documents for '{person}'.")
    rng = random.Random(seed)
    refs = [_ref_text(d) for d in docs]

    def episode(exclude: int | None = None) -> list[str]:
        ep = [r for i, r in enumerate(refs) if i != exclude]
        rng.shuffle(ep)
        return ep

    episodes = [episode()] + ([episode(i) for i in range(len(docs))] if len(docs) >= 3 else [])
    queries = [[text]] + ([[_ref_text(d, 2000)] for d in docs] if len(docs) >= 3 else [])
    R = luar_embed(episodes)
    Q = luar_embed(queries)
    luar = float(Q[0] @ R[0])
    own = [(d.title or d.id, float(Q[i + 1] @ R[i + 1])) for i, d in enumerate(docs)] if len(docs) >= 3 else []

    try:
        centroid = style_centroid(store)
    except FileNotFoundError:
        centroid = None
    scorer = StyleScorer(store.load_profile(), store.load_chunks(), centroid)
    st = scorer.score([text])[0]
    style = st.as_dict()
    tips = _tips(store, text, st, analyze([mask_spans(text)])[0])
    return ScoreReport(luar=luar, own=own, style=style, tips=tips)


def _tips(store: PersonStore, text: str, st, stats) -> list[str]:
    prof = store.load_profile()
    tips = []
    for key, d in (st.details.get("punct") or {}).items():
        more = "more" if d["observed"] > d["expected"] else "fewer"
        tips.append(f"uses {more} '{key}' than you do ({d['observed']} here, about {d['expected']} expected)")
    for gram, n in (st.details.get("overused") or {}).items():
        tips.append(f"overuses your phrase '{gram}' ({n} times)")
    if stats.sent_lens:
        med = float(np.median(stats.sent_lens))
        target = prof.sentence_len.q50
        if target and abs(med - target) / target > 0.3:
            tips.append(f"median sentence is {med:.0f} words; yours is about {target:.0f}")
    return tips
