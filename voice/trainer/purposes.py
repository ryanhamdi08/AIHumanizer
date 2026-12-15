"""Purpose cues for long-form writing (PLAN.md §3.6, §5.2).

A small, hand-curated lexicon of surface cues for argument moves and interactional markers
(after Hyland's metadiscourse categories and PDTB connective senses). It is deliberately
conservative: a sentence counts toward a purpose only if it contains an explicit cue. The full
phrase bank with LLM tagging is M2; this is enough to find what the corpus never shows.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class Purpose:
    name: str
    label: str  # plain-language description shown to the user
    need: float  # how often long-form rewrites need this move (0-1), a prior for ranking gaps
    cues: tuple[str, ...]  # regexes, matched case-insensitively on word boundaries


PURPOSES: list[Purpose] = [
    Purpose("counterargument", "raising an opposing view", 0.8, (
        r"some (people )?(argue|claim|say|believe|might say)", r"critics", r"opponents", r"skeptics",
        r"one (might|could) (argue|object|say)", r"it (could|might|can) be argued", r"on the other hand",
        r"a common objection", r"others (argue|claim|say|believe)",
    )),
    Purpose("concession", "conceding a point", 0.7, (
        r"admittedly", r"granted", r"to be fair", r"it is true that", r"it's true that", r"while it is true",
        r"even though", r"of course,", r"i (will |'ll )?admit", r"fair enough",
    )),
    Purpose("rebuttal", "answering an objection", 0.6, (
        r"but this (ignores|misses|overlooks|assumes)", r"this (ignores|misses|overlooks)",
        r"that said", r"even so", r"still,", r"nevertheless", r"nonetheless", r"the problem with this",
    )),
    Purpose("example", "giving an example", 0.9, (
        r"for example", r"for instance", r"such as", r"consider", r"take the case", r"e\.g\.",
        r"a good example", r"to illustrate", r"like when",
    )),
    Purpose("evidence_intro", "bringing in evidence or a source", 0.7, (
        r"according to", r"research (shows|suggests|finds|found)", r"studies (show|suggest|find|found)",
        r"evidence (shows|suggests)", r"data (show|shows|suggest)", r"(argues|writes|notes|points out) that",
        r"in (his|her|their) (book|article|essay|study)",
    )),
    Purpose("conclusion", "wrapping up", 0.8, (
        r"in conclusion", r"ultimately", r"in the end", r"overall", r"to sum up", r"all in all",
        r"in short", r"to conclude", r"in sum", r"at the end of the day",
    )),
    Purpose("hedge", "softening a claim", 0.7, (
        r"perhaps", r"maybe", r"possibly", r"probably", r"seems?", r"appears? to", r"likely",
        r"i think", r"i believe", r"arguably", r"somewhat", r"in some (ways|cases)", r"to some extent",
    )),
    Purpose("booster", "stressing certainty", 0.5, (
        r"clearly", r"certainly", r"definitely", r"undoubtedly", r"obviously", r"in fact", r"surely",
        r"without (a )?doubt", r"there is no question",
    )),
    Purpose("contrast", "contrasting two things", 0.8, (
        r"however", r"but", r"yet", r"in contrast", r"whereas", r"on the contrary", r"instead",
    )),
    Purpose("cause_result", "explaining a cause or result", 0.8, (
        r"because", r"since", r"therefore", r"thus", r"as a result", r"consequently", r"which means",
        r"that is why", r"so that",
    )),
    Purpose("rhetorical_question", "asking the reader a question", 0.4, ()),  # detected by '?'
    Purpose("personal_voice", "speaking from your own experience", 0.5, (
        r"i remember", r"when i was", r"in my experience", r"i've (seen|found|noticed)", r"personally",
        r"for me", r"i used to",
    )),
]
BY_NAME = {p.name: p for p in PURPOSES}
_COMPILED = {p.name: re.compile(r"\b(?:" + "|".join(p.cues) + r")\b", re.I) for p in PURPOSES if p.cues}
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def sentences(text: str) -> list[str]:
    return [s for s in _SENT_SPLIT.split(text.strip()) if s]


def purposes_in(sentence: str) -> set[str]:
    found = {name for name, rx in _COMPILED.items() if rx.search(sentence)}
    if sentence.rstrip().endswith("?"):
        found.add("rhetorical_question")
    return found


def count_purposes(texts: list[str]) -> Counter:
    """Number of sentences showing each purpose."""
    c: Counter = Counter()
    for t in texts:
        for s in sentences(t):
            c.update(purposes_in(s))
    return c


def examples_for(texts: list[str], purpose: str, k: int = 3) -> list[str]:
    out = []
    for t in texts:
        for s in sentences(t):
            if purpose in purposes_in(s):
                out.append(s)
                if len(out) >= k:
                    return out
    return out
