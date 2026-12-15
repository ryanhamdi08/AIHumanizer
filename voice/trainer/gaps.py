"""Find what a person's corpus does not show yet (PLAN.md §5.2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from voice.ingest.segment import paragraph_roles, style_paragraphs
from voice.schema import Document, StyleProfile
from voice.trainer.purposes import BY_NAME, PURPOSES, count_purposes

MIN_EXAMPLES = 3  # a purpose or structure with fewer examples than this is a gap
GapKind = Literal["purpose", "structure", "volume"]


@dataclass
class Gap:
    kind: GapKind
    name: str  # purpose name, "intro"/"conclusion", or "free_writing"
    label: str
    have: int
    want: int
    priority: float

    def describe(self) -> str:
        if self.kind == "volume":
            return self.label
        return f"{self.label}: {self.have} example(s) found, want at least {self.want}"


def find_gaps(docs: list[Document], profile: StyleProfile | None = None) -> list[Gap]:
    """Gaps ranked by priority (how much rewrites need it × how little data there is)."""
    texts = [t for d in docs for t in style_paragraphs(d)]
    counts = count_purposes(texts)
    gaps: list[Gap] = []
    for p in PURPOSES:
        have = counts.get(p.name, 0)
        if have < MIN_EXAMPLES:
            gaps.append(Gap("purpose", p.name, p.label, have, MIN_EXAMPLES,
                            p.need * (MIN_EXAMPLES - have) / MIN_EXAMPLES))

    # Openings and conclusions: imported documents of 3+ paragraphs, plus trainer answers tagged so.
    role_counts = {"intro": 0, "conclusion": 0}
    for d in docs:
        for role in paragraph_roles(d):
            if role in role_counts and (len(d.paragraphs) >= 3 or d.source == "elicited"):
                role_counts[role] += 1
    for role, label in (("intro", "opening a piece"), ("conclusion", "ending a piece")):
        have = role_counts[role]
        if have < MIN_EXAMPLES:
            gaps.append(Gap("structure", role, label, have, MIN_EXAMPLES, 0.9 * (MIN_EXAMPLES - have) / MIN_EXAMPLES))

    # Not enough writing overall, or key rates too uncertain: ask for free writing.
    words = sum(d.n_words for d in docs if d.source == "imported")
    uncertain = 0
    if profile is not None:
        for lo, hi in profile.stat_confidence.values():
            mid = (lo + hi) / 2
            if mid > 0 and (hi - lo) / 2 > 0.5 * mid:
                uncertain += 1
    if words < 20_000 or uncertain >= 5:
        reason = f"only {words:,} words of imported writing" if words < 20_000 else \
            f"{uncertain} habits are still uncertain"
        gaps.append(Gap("volume", "free_writing", f"More everyday writing helps ({reason})",
                        words, 20_000, 0.6 if words < 10_000 else 0.4))
    return sorted(gaps, key=lambda g: -g.priority)


def purpose_label(name: str) -> str:
    return BY_NAME[name].label if name in BY_NAME else name
