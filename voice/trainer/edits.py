"""Capture the user's corrections to a rewrite as parallel pairs (trainer prompt type 6, §5.3)."""

from __future__ import annotations

import difflib
import re

from voice.schema import ParallelPair
from voice.store import PersonStore


def _paragraphs(text: str) -> list[str]:
    return [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", text) if p.strip()
            and not p.lstrip().startswith(("#", "- ", "> "))]


def save_edit_pairs(person: str, original: str, edited: str, min_change: float = 0.03) -> int:
    """Align paragraphs of the tool's output and the user's edit; store changed pairs."""
    a, b = _paragraphs(original), _paragraphs(edited)
    store = PersonStore(person)
    n = 0
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "replace":
            continue
        # Pair paragraphs one-to-one within the replaced region.
        for x, y in zip(a[i1:i2], b[j1:j2]):
            change = 1 - difflib.SequenceMatcher(a=x, b=y).ratio()
            if change >= min_change:
                store.add_pair(ParallelPair(neutral=x, personal=y, prompt_type="edit"))
                n += 1
    return n
