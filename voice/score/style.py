"""Style scoring of candidates against a person's profile (§4.6).

Every term is computed by the same feature code used to build the profile.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

from voice.ingest.clean import mask_spans
from voice.profile.build import TYPICAL_PUNCT, habitual_phrases
from voice.profile.features import ParaStats, analyze, mattr
from voice.schema import Chunk, StyleProfile


def jsd(p: dict[str, float], q: dict[str, float], keys: list[str] | None = None, eps: float = 1e-3) -> float:
    """Jensen-Shannon divergence (base 2, in [0, 1]) between two count/rate dicts over `keys`."""
    keys = keys or sorted(set(p) | set(q))
    if not keys:
        return 0.0
    a = np.array([p.get(k, 0.0) for k in keys], dtype=float) + eps
    b = np.array([q.get(k, 0.0) for k in keys], dtype=float) + eps
    a /= a.sum()
    b /= b.sum()
    m = (a + b) / 2
    return float(0.5 * (a * np.log2(a / m)).sum() + 0.5 * (b * np.log2(b / m)).sum())


class CopyIndex:
    """Hashed 8-grams of the person's corpus, to find long verbatim copies."""

    def __init__(self, chunks: list[Chunk], n: int = 8):
        self.n = n
        self.grams: set[int] = set()
        for c in chunks:
            toks = _toks(c.text)
            for i in range(len(toks) - n + 1):
                self.grams.add(hash(tuple(toks[i : i + n])))

    def longest_copied_span(self, text: str) -> int:
        toks = _toks(text)
        n = self.n
        best = run = 0
        for i in range(len(toks) - n + 1):
            if hash(tuple(toks[i : i + n])) in self.grams:
                run += 1
                best = max(best, run + n - 1)
            else:
                run = 0
        return best


def _toks(text: str) -> list[str]:
    return re.findall(r"\w+|[^\w\s]", text.lower())


@dataclass
class StyleScore:
    style_cos: float = 0.0
    fw_jsd: float = 0.0
    posnoise_jsd: float = 0.0
    ngram_coverage: float = 0.0
    punct_gap: float = 0.0
    ttr_gap: float = 0.0
    sent_sd_gap: float = 0.0
    sent_len_gap: float = 0.0  # |median sentence length - person's median| / person's median
    caricature: float = 0.0
    copy_span: int = 0
    details: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        d = {k: getattr(self, k) for k in (
            "style_cos", "fw_jsd", "posnoise_jsd", "ngram_coverage", "punct_gap",
            "ttr_gap", "sent_sd_gap", "sent_len_gap", "caricature", "copy_span")}
        return {k: round(float(v), 4) for k, v in d.items()}


class StyleScorer:
    def __init__(self, profile: StyleProfile, chunks: list[Chunk], centroid: np.ndarray | None,
                 max_copy_span: int = 8):
        self.p = profile
        self.copy = CopyIndex(chunks)
        self.centroid = centroid
        self.max_copy_span = max_copy_span
        self.phrases = habitual_phrases(profile, 40)
        self.fw_keys = list(profile.function_word_rates)[:100]
        self.pos_keys = [k for k in profile.posnoise_ngrams if len(k.split()) <= 3][:1500]

    def score(self, texts: list[str], style_emb: np.ndarray | None = None) -> list[StyleScore]:
        # Same view of the text as the profile: protected spans (citations, quotes, URLs) masked.
        stats = analyze([mask_spans(t) for t in texts])
        out = []
        for i, (text, st) in enumerate(zip(texts, stats)):
            s = StyleScore()
            if style_emb is not None and self.centroid is not None:
                s.style_cos = float(style_emb[i] @ self.centroid)
            s.fw_jsd = jsd(dict(st.function_words), self.p.function_word_rates, self.fw_keys)
            s.posnoise_jsd = self._pos_jsd(st)
            s.ngram_coverage = self._coverage(st)
            s.punct_gap, s.details["punct"] = self._punct_gap(st)
            s.ttr_gap = abs(mattr(st.words, 50) - self.p.ttr_by_window.get(50, 0.0))
            s.sent_sd_gap = self._sd_gap(st)
            target = self.p.sentence_len.q50
            if st.sent_lens and target:
                s.sent_len_gap = abs(float(np.median(st.sent_lens)) - target) / target
            s.caricature, s.details["overused"] = self._caricature(text, st)
            s.copy_span = self.copy.longest_copied_span(text)
            out.append(s)
        return out

    def _pos_jsd(self, st: ParaStats) -> float:
        cand = {k: v for k, v in st.posnoise.items() if len(k.split()) <= 3}
        keys = self.pos_keys + ["<other>"]
        cand_known = {k: cand.get(k, 0) for k in self.pos_keys}
        cand_known["<other>"] = sum(v for k, v in cand.items() if k not in cand_known)
        prof = dict(self.p.posnoise_ngrams)
        prof["<other>"] = 0.0
        return jsd(cand_known, prof, keys)

    def _coverage(self, st: ParaStats) -> float:
        grams = [g for g in st.ngrams if len(g.split()) in (2, 3)]
        if not grams:
            return 0.0
        hits = sum(st.ngrams[g] for g in grams if g in self.p.top_word_ngrams)
        return hits / sum(st.ngrams[g] for g in grams)

    def _punct_gap(self, st: ParaStats) -> tuple[float, dict]:
        """Mean absolute difference in punctuation rates, scaled by typical rates (Poisson-aware)."""
        if not st.n_tokens:
            return 0.0, {}
        gaps, detail = [], {}
        for key in TYPICAL_PUNCT:
            expected = self.p.punctuation_rates.get(key, 0.0) * st.n_tokens / 1000
            observed = st.punct.get(key, 0)
            # How surprising is the observed count given the person's rate? (z-like, Poisson)
            z = (observed - expected) / math.sqrt(expected + 0.5)
            gaps.append(abs(z))
            if abs(z) > 2:
                detail[key] = {"observed": observed, "expected": round(expected, 2)}
        return float(np.mean(gaps)), detail

    def _sd_gap(self, st: ParaStats) -> float:
        if len(st.sent_lens) < 2:
            return 0.0
        target = self.p.sentence_len_sd_within_para.q50 or 1.0
        return abs(float(np.std(st.sent_lens)) - target) / target

    def _caricature(self, text: str, st: ParaStats) -> tuple[float, dict]:
        """Habitual phrases used well above the person's rate (allowing for short-text noise)."""
        low = " " + " ".join(_toks(text)) + " "
        pen, over = 0.0, {}
        for gram, rate in self.phrases:
            count = low.count(f" {gram} ")
            if not count:
                continue
            expected = rate * st.n_tokens / 1000
            allowed = expected + 2 * math.sqrt(expected) + 1
            if count > allowed:
                pen += count - allowed
                over[gram] = count
        return pen, over


# Weights for the combined score. Positive terms are rewarded, negative penalized.
# Set from the M0 calibration (author-separation AUC of each term, 30 authors each):
#   term            CCAT50 (news)  Blog
#   ngram_coverage  0.97           0.73
#   style_cos       0.60           0.75
#   posnoise_jsd    0.76           0.64
#   punct_gap       0.58           0.64
#   fw_jsd          0.67           0.57
#   ttr_gap         0.57           0.54
# Tuned properly on dev authors in M2.
DEFAULT_WEIGHTS = {
    "style_cos": 1.0,
    "ngram_coverage": 1.0,
    "posnoise_jsd": -0.75,
    "punct_gap": -0.75,
    "fw_jsd": -0.5,
    "ttr_gap": -0.25,
    "sent_sd_gap": -0.5,
}


def combine(scores: list[StyleScore], max_copy_span: int = 8,
            weights: dict[str, float] | None = None) -> list[float]:
    """z-normalize each term across candidates, weight, and subtract hard penalties."""
    w = weights or DEFAULT_WEIGHTS
    n = len(scores)
    total = np.zeros(n)
    for key, wt in w.items():
        vals = np.array([getattr(s, key) for s in scores], dtype=float)
        sd = vals.std()
        z = (vals - vals.mean()) / sd if n > 1 and sd > 1e-9 else np.zeros(n)
        total += wt * z
    for i, s in enumerate(scores):
        total[i] -= 1.0 * s.caricature
        total[i] -= 0.5 * max(0, s.copy_span - max_copy_span)
    return total.tolist()
