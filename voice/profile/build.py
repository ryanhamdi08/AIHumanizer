"""Build a StyleProfile from documents and render it as a plain-language sheet (§3.5, §4.3)."""

from __future__ import annotations

import math
from collections import Counter

from voice.config import get_settings
from voice.ingest.segment import paragraph_roles, style_paragraphs
from voice.lexicons import FUNCTION_WORDS
from voice.profile.features import (
    ParaStats,
    aggregate,
    analyze,
    bootstrap_rates,
    compression_ratio,
    dist,
    mattr,
)
from voice.schema import Dist, Document, StructureProfile, StyleProfile

# Rough rates per 1k tokens in edited English prose. Only used to word the profile sheet
# ("rarely", "often"); not used in scoring. Heuristic values, not from a cited source.
TYPICAL_PUNCT = {
    "comma": 50.0, "semicolon": 1.5, "colon": 2.5, "em_dash": 2.0, "en_dash": 0.5,
    "paren": 3.0, "exclamation": 0.5, "question": 2.5, "ellipsis": 0.3, "double_quote": 4.0,
}
PUNCT_LABEL = {
    "comma": "commas", "semicolon": "semicolons", "colon": "colons", "em_dash": "em dashes (—)",
    "en_dash": "en dashes (–)", "spaced_hyphen": "spaced hyphens ( - ) as dashes",
    "paren": "parentheses", "exclamation": "exclamation marks", "question": "question marks",
    "ellipsis": "ellipses", "double_quote": "quotation marks (scare quotes, quoted phrases)",
    "single_quote_pair": "single curly quotes",
}


def tier_for(n_words: int) -> str:
    return "S" if n_words < 10_000 else "M" if n_words < 40_000 else "L"


def analyze_documents(docs: list[Document]) -> tuple[list[ParaStats], list[float], list[tuple[int, int]]]:
    """Analyze every paragraph. Returns stats, weights, and (doc_index, paragraph_index) keys."""
    s = get_settings()
    texts, weights, keys = [], [], []
    for di, d in enumerate(docs):
        w = s.elicited_weight if d.source == "elicited" else 1.0
        for pi, t in enumerate(style_paragraphs(d)):
            texts.append(t)
            weights.append(w)
            keys.append((di, pi))
    return analyze(texts), weights, keys


def build_profile(person_id: str, docs: list[Document]) -> StyleProfile:
    stats, weights, keys = analyze_documents(docs)
    ag = aggregate(stats, weights)
    n_words = int(sum(st.n_words for st, w in zip(stats, weights) if w == 1.0))
    min_count = 3 if n_words >= 10_000 else 2

    def rates(counter: Counter, top: int, min_c: float = 1) -> dict[str, float]:
        return {k: round(ag.rate(v), 4) for k, v in counter.most_common(top) if v >= min_c}

    # Paragraph-level structure
    roles_by_doc = [paragraph_roles(d) for d in docs]
    # Paragraph lengths from imported writing only: trainer answers are short by design.
    para_words = [st.n_words for st, w in zip(stats, weights) if w == 1.0]
    body_openers: Counter = Counter()
    intro_lens, concl_lens = [], []
    for (di, pi), st in zip(keys, stats):
        role = roles_by_doc[di][pi]
        if role == "body" and st.opener:
            body_openers[st.opener] += 1
        elif role == "intro":
            intro_lens.append(st.n_words)
        elif role == "conclusion":
            concl_lens.append(st.n_words)
    n_body = sum(body_openers.values()) or 1
    sd_within = []
    for st in stats:
        if len(st.sent_lens) >= 2:
            m = sum(st.sent_lens) / len(st.sent_lens)
            sd_within.append(math.sqrt(sum((x - m) ** 2 for x in st.sent_lens) / len(st.sent_lens)))

    imported = [d for d in docs if d.source == "imported"]
    words_total = max(1.0, ag.n_words)
    structure = StructureProfile(
        paragraph_len_words=Dist(**dist(para_words)),
        paragraphs_per_doc=Dist(**dist([len(d.paragraphs) for d in imported])),
        doc_len_words=Dist(**dist([d.n_words for d in imported])),
        heading_rate=1000 * sum(sum(b.kind == "heading" for b in d.blocks) for d in imported) / words_total,
        list_rate=1000 * sum(sum(b.kind == "list" for b in d.blocks) for d in imported) / words_total,
        first_person_rate=1000 * ag.first_person / words_total,
        question_rate=1000 * ag.questions / words_total,
        intro_len_words=Dist(**dist(intro_lens)),
        conclusion_len_words=Dist(**dist(concl_lens)),
    )

    us, uk = ag.us_spellings, ag.uk_spellings
    spelling = "US" if us > 2 * uk else "UK" if uk > 2 * us else "mixed"

    top_fw = [w for w, _ in ag.function_words.most_common(15)]
    ci_keys = {f"fw:{w}": (lambda s, w=w: s.function_words.get(w, 0)) for w in top_fw}
    ci_keys.update({f"punct:{p}": (lambda s, p=p: s.punct.get(p, 0)) for p in TYPICAL_PUNCT})

    return StyleProfile(
        person_id=person_id,
        n_words=n_words,
        n_docs=len(imported),
        tier=tier_for(n_words),
        function_word_rates=rates(ag.function_words, 300),
        top_word_ngrams=rates(ag.ngrams, 4000, min_count),
        char_ngram_rates=rates(ag.chars, 800),
        posnoise_ngrams=rates(ag.posnoise, 3000, min_count),
        punctuation_rates={k: round(ag.rate(v), 4) for k, v in ag.punct.items()},
        contraction_rate=ag.rate(ag.contractions),
        spelling_variant=spelling,
        ttr_by_window={w: round(mattr(ag.words, w), 4) for w in (50, 100, 250)},
        compression_ratio=round(compression_ratio(ag.raw), 4),
        sentence_len=Dist(**dist(ag.sent_lens)),
        sentence_len_sd_within_para=Dist(**dist(sd_within)),
        para_openers={k: round(v / n_body, 4) for k, v in body_openers.most_common(30)},
        casing={
            "lowercase_sentence_start": ag.lowercase_starts / max(1.0, ag.n_sents),
            "allcaps_per_1k": ag.rate(ag.allcaps),
        },
        structure=structure,
        stat_confidence=bootstrap_rates(stats, ci_keys),
    )


# --- profile sheet ----------------------------------------------------------------------


def _background_rate(word: str) -> float:
    """Expected rate per 1k tokens in general English (wordfreq)."""
    from wordfreq import zipf_frequency

    return 10 ** zipf_frequency(word, "en") / 1e6


def habitual_phrases(profile: StyleProfile, k: int = 25) -> list[tuple[str, float]]:
    """Frequent 3-4-word phrases made mostly of function words: habits, not topic words."""
    out = []
    for gram, rate in profile.top_word_ngrams.items():
        toks = gram.split()
        if len(toks) < 3 or any(t.isdigit() or t == "-" for t in toks) or not any(t[0].isalpha() for t in toks):
            continue
        content = [t for t in toks if t[0].isalnum() and t not in FUNCTION_WORDS]
        if len(content) <= 1 and not (content and toks[-1] == content[0] and len(toks) == 3):
            out.append((gram, rate))
        if len(out) >= k:
            break
    return out


def distinctive_function_words(profile: StyleProfile, k: int = 12) -> tuple[list, list]:
    """Function words used much more, or much less, than general English."""
    over, under = [], []
    for w in sorted(FUNCTION_WORDS):
        if w.startswith("'") or w == "n't":
            continue
        bg = _background_rate(w)
        if bg < 0.2:
            continue
        r = profile.function_word_rates.get(w, 0.0)
        ratio = (r + 0.05) / (bg + 0.05)
        if ratio >= 1.8 and r >= 0.5:
            over.append((w, r, ratio))
        elif ratio <= 0.35 and bg >= 1.0:
            under.append((w, r, ratio))
    over.sort(key=lambda x: -x[2])
    under.sort(key=lambda x: x[2])
    return over[:k], under[:k]


def _punct_line(label: str, rate: float, typical: float) -> str:
    if rate < 0.05:
        return f"- Never uses {label}."
    ratio = rate / typical if typical else 1
    how = "Rarely uses" if ratio < 0.4 else "Often uses" if ratio > 2.0 else "Uses a typical amount of"
    return f"- {how} {label} ({rate:.1f})."


def render_profile_sheet(profile: StyleProfile) -> str:
    """Plain-language description of the person's habits, for the generation prompt."""
    p, st = profile, profile.structure
    sl = p.sentence_len
    lines = [
        f"Corpus: {p.n_words:,} words across {p.n_docs} documents.",
        "",
        "Rhythm:",
        f"- Sentences: median {sl.q50:.0f} words; most fall between {sl.q10:.0f} and {sl.q90:.0f}. "
        f"Within a paragraph, sentence length varies by about ±{p.sentence_len_sd_within_para.q50:.0f} words.",
        f"- Body paragraphs: median {st.paragraph_len_words.q50:.0f} words "
        f"(range {st.paragraph_len_words.q10:.0f}–{st.paragraph_len_words.q90:.0f}).",
    ]
    if st.intro_len_words.n:
        lines.append(f"- Opening paragraphs: median {st.intro_len_words.q50:.0f} words; "
                     f"closing paragraphs: median {st.conclusion_len_words.q50:.0f} words.")
    lines += ["", "Punctuation (per 1,000 words):"]
    enough = p.n_words >= 3000
    for key, typical in TYPICAL_PUNCT.items():
        r = p.punctuation_rates.get(key, 0.0)
        if r == 0 and not enough:
            continue
        lines.append(_punct_line(PUNCT_LABEL[key], r, typical))
    if p.punctuation_rates.get("spaced_hyphen", 0) > 1:
        lines.append(f"- Uses spaced hyphens ( - ) as dashes ({p.punctuation_rates['spaced_hyphen']:.1f}).")

    lines += ["", "Voice:"]
    c = p.contraction_rate
    lines.append(f"- Contractions: {'none' if c == 0 else 'rare' if c < 3 else 'frequent' if c > 15 else 'moderate'} "
                 f"({c:.1f} per 1,000 words).")
    fp = st.first_person_rate
    lines.append(f"- First person (I/we): {'avoids it' if fp < 2 else 'uses it freely' if fp > 20 else 'sometimes'} "
                 f"({fp:.1f} per 1,000 words).")
    if st.question_rate > 0:
        lines.append(f"- Questions: {st.question_rate:.1f} question sentences per 1,000 words.")
    lines.append(f"- Spelling: {p.spelling_variant}.")
    if p.casing.get("lowercase_sentence_start", 0) > 0.05:
        lines.append("- Often starts sentences in lowercase.")
    if st.heading_rate > 0.5:
        lines.append(f"- Uses headings ({st.heading_rate:.1f} per 1,000 words).")
    else:
        lines.append("- Rarely or never uses headings.")
    lines.append(f"- {'Uses bullet/numbered lists' if st.list_rate > 1 else 'Rarely uses lists'} "
                 f"({st.list_rate:.1f} items per 1,000 words).")

    openers = [w for w, share in p.para_openers.items() if share >= 0.03][:8]
    if openers:
        lines += ["", "Common first words of body paragraphs: " + ", ".join(f"'{w}'" for w in openers) + "."]

    over, under = distinctive_function_words(p)
    if over:
        lines.append("Uses these more than most writers: " + ", ".join(f"'{w}'" for w, *_ in over) + ".")
    if under:
        lines.append("Rarely or never uses: " + ", ".join(f"'{w}'" for w, *_ in under) + ".")

    phrases = habitual_phrases(p, 15)
    if phrases:
        lines += ["", "Habitual phrases (rate per 1,000 words; match these rates, do not exceed them):"]
        lines += [f"- \"{g}\" ({r:.2f})" for g, r in phrases]
    return "\n".join(lines)
