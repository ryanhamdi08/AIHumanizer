"""Stylometric feature extraction (PLAN.md §3.5).

`analyze()` turns texts into per-paragraph `ParaStats`. `aggregate()` sums them with weights.
The same code measures a person's corpus and a candidate rewrite, so they are comparable.
"""

from __future__ import annotations

import gzip
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from voice.ingest.clean import PLACEHOLDER
from voice.lexicons import (
    CONTRACTION_TOKENS,
    FIRST_PERSON,
    FUNCTION_WORDS,
    PUNCT_PATTERNS,
    UK_WORDS,
    US_WORDS,
)

NGRAM_ORDERS = (2, 3, 4)
POSNOISE_ORDERS = (1, 2, 3, 4)
CHAR_ORDERS = (2, 3, 4)
_PUNCT_RE = {k: re.compile(v) for k, v in PUNCT_PATTERNS.items()}


@lru_cache(maxsize=1)
def nlp():
    import spacy

    return spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])


@dataclass
class ParaStats:
    n_tokens: int = 0  # non-space tokens excluding placeholders
    n_words: int = 0  # word-like tokens
    words: list[str] = field(default_factory=list)  # lowercased word tokens (for TTR)
    function_words: Counter = field(default_factory=Counter)
    ngrams: Counter = field(default_factory=Counter)  # "a b", "a b c", ...
    posnoise: Counter = field(default_factory=Counter)
    chars: Counter = field(default_factory=Counter)
    punct: Counter = field(default_factory=Counter)
    sent_lens: list[int] = field(default_factory=list)
    opener: str = ""
    contractions: int = 0
    first_person: int = 0
    questions: int = 0
    lowercase_starts: int = 0
    allcaps: int = 0
    us_spellings: int = 0
    uk_spellings: int = 0
    raw: str = ""

    @property
    def n_sents(self) -> int:
        return len(self.sent_lens)


def _norm(tok: str) -> str:
    return tok.lower().replace("’", "'")


def _is_word(tok) -> bool:
    return any(c.isalnum() for c in tok.text) and tok.text != PLACEHOLDER


def analyze(texts: list[str], batch_size: int = 64) -> list[ParaStats]:
    """Per-paragraph statistics for each text (texts may already contain PLACEHOLDER masks)."""
    out: list[ParaStats] = []
    for text, doc in zip(texts, nlp().pipe(texts, batch_size=batch_size)):
        st = ParaStats(raw=text)
        visible = text.replace(PLACEHOLDER, " ")
        for name, rx in _PUNCT_RE.items():
            c = len(rx.findall(visible))
            if c:
                st.punct[name] = c
        low = re.sub(r"\s+", " ", visible.lower())
        for n in CHAR_ORDERS:
            st.chars.update(low[i : i + n] for i in range(len(low) - n + 1))

        first_word_seen = False
        for sent in doc.sents:
            toks = [t for t in sent if not t.is_space]
            words = [t for t in toks if _is_word(t)]
            if not words:
                continue
            st.sent_lens.append(len(words))
            if sent.text.rstrip().endswith("?"):
                st.questions += 1
            first_alpha = next((t for t in words if t.text[0].isalpha()), None)
            if first_alpha is not None and first_alpha.text[0].islower():
                st.lowercase_starts += 1
            # Sequences for n-grams; placeholders break the window.
            seq: list[list[str]] = [[]]
            pseq: list[list[str]] = [[]]
            for t in toks:
                if t.text == PLACEHOLDER:
                    seq.append([])
                    pseq.append([])
                    continue
                w = _norm(t.text)
                st.n_tokens += 1
                if _is_word(t):
                    st.n_words += 1
                    st.words.append(w)
                    if not first_word_seen:
                        st.opener = w
                        first_word_seen = True
                    if w in FUNCTION_WORDS:
                        st.function_words[w] += 1
                    if w in CONTRACTION_TOKENS or (w == "'s" and t.pos_ == "AUX"):
                        st.contractions += 1
                    if w in FIRST_PERSON:
                        st.first_person += 1
                    if len(t.text) >= 2 and t.text.isupper() and t.text.isalpha():
                        st.allcaps += 1
                    if w in US_WORDS:
                        st.us_spellings += 1
                    elif w in UK_WORDS:
                        st.uk_spellings += 1
                seq[-1].append(w)
                if t.is_punct or w in FUNCTION_WORDS:
                    pseq[-1].append(w)
                else:
                    pseq[-1].append(t.pos_)
            for s in seq:
                for n in NGRAM_ORDERS:
                    for i in range(len(s) - n + 1):
                        st.ngrams[" ".join(s[i : i + n])] += 1
            for s in pseq:
                for n in POSNOISE_ORDERS:
                    for i in range(len(s) - n + 1):
                        st.posnoise[" ".join(s[i : i + n])] += 1
        out.append(st)
    return out


@dataclass
class Aggregate:
    """Weighted sums over paragraphs."""

    n_tokens: float = 0.0
    n_words: float = 0.0
    function_words: Counter = field(default_factory=Counter)
    ngrams: Counter = field(default_factory=Counter)
    posnoise: Counter = field(default_factory=Counter)
    chars: Counter = field(default_factory=Counter)
    punct: Counter = field(default_factory=Counter)
    contractions: float = 0.0
    first_person: float = 0.0
    questions: float = 0.0
    lowercase_starts: float = 0.0
    allcaps: float = 0.0
    us_spellings: float = 0.0
    uk_spellings: float = 0.0
    n_sents: float = 0.0
    sent_lens: list[int] = field(default_factory=list)
    words: list[str] = field(default_factory=list)
    raw: list[str] = field(default_factory=list)

    def rate(self, count: float) -> float:
        return 1000.0 * count / self.n_tokens if self.n_tokens else 0.0


def aggregate(stats: list[ParaStats], weights: list[float] | None = None) -> Aggregate:
    weights = weights or [1.0] * len(stats)
    ag = Aggregate()
    for st, w in zip(stats, weights):
        ag.n_tokens += w * st.n_tokens
        ag.n_words += w * st.n_words
        for name in ("function_words", "ngrams", "posnoise", "chars", "punct"):
            target: Counter = getattr(ag, name)
            for k, v in getattr(st, name).items():
                target[k] += w * v
        for name in ("contractions", "first_person", "questions", "lowercase_starts", "allcaps",
                     "us_spellings", "uk_spellings"):
            setattr(ag, name, getattr(ag, name) + w * getattr(st, name))
        ag.n_sents += w * st.n_sents
        ag.sent_lens.extend(st.sent_lens)
        ag.words.extend(st.words)
        ag.raw.append(st.raw)
    return ag


def mattr(words: list[str], window: int) -> float:
    """Moving-average type-token ratio."""
    if not words:
        return 0.0
    if len(words) <= window:
        return len(set(words)) / len(words)
    counts: Counter = Counter(words[:window])
    total = len(counts)
    for i in range(window, len(words)):
        out_w, in_w = words[i - window], words[i]
        counts[out_w] -= 1
        if counts[out_w] == 0:
            del counts[out_w]
        counts[in_w] += 1
        total += len(counts)
    return total / (len(words) - window + 1) / window


def compression_ratio(texts: list[str]) -> float:
    raw = "\n".join(t.replace(PLACEHOLDER, "") for t in texts).encode()
    return len(gzip.compress(raw)) / len(raw) if raw else 0.0


def dist(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "mean": 0.0, "sd": 0.0, "q10": 0.0, "q50": 0.0, "q90": 0.0}
    a = np.asarray(values, dtype=float)
    return {
        "n": int(a.size),
        "mean": float(a.mean()),
        "sd": float(a.std()),
        "q10": float(np.quantile(a, 0.1)),
        "q50": float(np.quantile(a, 0.5)),
        "q90": float(np.quantile(a, 0.9)),
    }


def bootstrap_rates(stats: list[ParaStats], keys: dict[str, callable], n_boot: int = 200,
                    seed: int = 0) -> dict[str, tuple[float, float]]:
    """90% bootstrap intervals (over paragraphs) for per-1k-token rates.

    `keys` maps a name to a function ParaStats -> count.
    """
    if len(stats) < 2:
        return {}
    rng = np.random.default_rng(seed)
    tokens = np.array([s.n_tokens for s in stats], dtype=float)
    out = {}
    idx = rng.integers(0, len(stats), size=(n_boot, len(stats)))
    tok_sums = tokens[idx].sum(axis=1)
    tok_sums[tok_sums == 0] = 1
    for name, fn in keys.items():
        counts = np.array([fn(s) for s in stats], dtype=float)
        rates = 1000 * counts[idx].sum(axis=1) / tok_sums
        out[name] = (float(np.quantile(rates, 0.05)), float(np.quantile(rates, 0.95)))
    return out
