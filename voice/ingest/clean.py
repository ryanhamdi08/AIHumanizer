"""Protected spans and de-duplication (PLAN.md §3.2).

Protected spans (quotations of others, citations, URLs, footnote markers) are kept verbatim
in rewrites and excluded from style statistics.
"""

from __future__ import annotations

import re

from voice.schema import Block, Document, Span

PLACEHOLDER = "QSPAN"

_AUTHOR = r"[A-Z][A-Za-z'\-]+(?:\s+(?:and|&)\s+[A-Z][A-Za-z'\-]+)?(?:\s+et\s+al\.?)?"
_YEAR = r"(?:1[5-9]\d\d|20\d\d)[a-z]?|n\.d\."
_PAGES = r"(?:,?\s*(?:pp?\.|p\.)\s*\d+(?:[-–]\d+)?)?"
PATTERNS: list[tuple[str, re.Pattern]] = [
    # URLs, without trailing sentence punctuation or an unbalanced closing bracket
    ("url", re.compile(r"(?:https?://|www\.)[^\s<>\"]*[^\s<>\".,;:!?)\]]")),
    ("email", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    # (Smith 2020), (Smith & Jones, 2020, p. 4; Lee et al. 2019)
    (
        "citation",
        re.compile(
            rf"\((?:see\s+|cf\.\s+|e\.g\.,?\s+)?{_AUTHOR},?\s+(?:{_YEAR}){_PAGES}"
            rf"(?:;\s*{_AUTHOR},?\s+(?:{_YEAR}){_PAGES})*\)"
        ),
    ),
    # Smith (2020) argues ... -> protect the "(2020)" part
    ("citation", re.compile(rf"(?<=[A-Za-z.] )\((?:{_YEAR}){_PAGES}\)")),
    # Source attributions: (Chicago Booth Review), (Liang et al.), (arXiv 2507.17944), (OpenAI)
    (
        "citation",
        re.compile(r"\((?=[^)]{2,60}\))(?:[A-Z][\w.&'\-]*|arXiv)"
                   r"(?:,?\s+(?:[A-Z][\w.&'\-]*|et\s+al\.?|of|and|for|the|&|\d[\w./:\-]*))*\)"),
    ),
    # [3], [3, 4], [3–7]
    ("citation", re.compile(r"\[\d+(?:\s*[-–,]\s*\d+)*\]")),
    # footnote markers: superscript digits, or ^1
    ("footnote", re.compile(r"[¹²³⁰-⁹]+|\^\d+")),
    ("code", re.compile(r"`[^`]+`")),
    # Quotations of 4+ words (shorter quoted bits are usually scare quotes, i.e. the author's own voice)
    ("quote", re.compile(r"“[^”]{3,}”|\"[^\"]{3,}\"")),
]


def find_spans(text: str) -> list[Span]:
    spans: list[Span] = []
    taken = [False] * len(text)
    for kind, pat in PATTERNS:
        for m in pat.finditer(text):
            if kind == "quote" and len(m.group().split()) < 4:
                continue
            if any(taken[m.start() : m.end()]):
                continue
            spans.append(Span(start=m.start(), end=m.end(), kind=kind))
            for i in range(m.start(), m.end()):
                taken[i] = True
    return sorted(spans, key=lambda s: s.start)


def mark_spans(doc: Document) -> Document:
    blocks = []
    for b in doc.blocks:
        if b.kind in {"paragraph", "list", "heading"}:
            b = b.model_copy(update={"spans": find_spans(b.text)})
        blocks.append(b)
    return doc.model_copy(update={"blocks": blocks})


def style_text(block: Block) -> str:
    """Block text with protected spans replaced by a placeholder token, for style statistics."""
    if not block.spans:
        return block.text
    out, last = [], 0
    for s in block.spans:
        out.append(block.text[last : s.start])
        out.append(PLACEHOLDER)
        last = s.end
    out.append(block.text[last:])
    return "".join(out)


def mask_spans(text: str) -> str:
    """Plain text with protected spans replaced by the placeholder (same view as style_text)."""
    spans = find_spans(text)
    out, last = [], 0
    for sp in spans:
        out.append(text[last : sp.start])
        out.append(PLACEHOLDER)
        last = sp.end
    out.append(text[last:])
    return "".join(out)


def protected_strings(block: Block) -> list[str]:
    return [block.text[s.start : s.end] for s in block.spans]


def _shingles(text: str, n: int = 5) -> set[int]:
    words = re.findall(r"\w+", text.lower())
    return {hash(tuple(words[i : i + n])) for i in range(max(1, len(words) - n + 1))}


def dedupe(docs: list[Document], threshold: float = 0.8) -> tuple[list[Document], list[Document]]:
    """Drop near-duplicate documents (e.g. several drafts of one essay), keeping the newest.

    Returns (kept, dropped).
    """
    order = sorted(docs, key=lambda d: d.timestamp.timestamp() if d.timestamp else 0, reverse=True)
    kept: list[Document] = []
    kept_sh: list[set[int]] = []
    dropped: list[Document] = []
    for d in order:
        sh = _shingles(" ".join(b.text for b in d.paragraphs))
        dup = False
        for ks in kept_sh:
            inter = len(sh & ks)
            if inter and inter / min(len(sh), len(ks)) >= threshold:
                dup = True
                break
        if dup:
            dropped.append(d)
        else:
            kept.append(d)
            kept_sh.append(sh)
    return kept, dropped
