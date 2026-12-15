"""Generation prompts (§4.3). Stable parts go first so they are prompt-cached across paragraphs."""

from __future__ import annotations

from voice.generate.neutralize import PlanParagraph
from voice.ingest.clean import PLACEHOLDER
from voice.schema import Chunk, ParallelPair

INSTRUCTIONS = """You rewrite text so that it reads as if one specific person wrote it. You are given \
a description of that person's writing habits, measured from their own documents, and real \
paragraphs they wrote.

Rules:
1. Meaning: keep every claim. Add no facts, examples, opinions, or hedges that are not in the \
claims. Drop nothing.
2. Must-keep strings: reproduce them exactly as given.
3. Habits: match the person's measured rates (sentence length and its variation, punctuation, \
contractions, first person, paragraph openers, function words). The target is their normal \
frequency, not the maximum: do not cram in their signature phrases.
4. Exemplars show how the person sounds. Do not copy their content, and do not reuse any run of \
more than six words from them.
5. Do not write in the default assistant style: no "Moreover/Furthermore/Additionally" unless \
the person uses them, no rule-of-three lists for rhythm, no summary sentence at the end of a \
paragraph, no em dashes unless the person uses them, no "It's worth noting", "delve", \
"crucial", "landscape", "in today's world".
6. Output only the rewritten paragraph: no preamble, no quotes around it, no notes."""


def stable_system(profile_sheet: str) -> str:
    return f"{INSTRUCTIONS}\n\n<writing_profile>\n{profile_sheet}\n</writing_profile>"


def exemplar_block(exemplars: list[Chunk], pairs: list[ParallelPair]) -> str:
    parts = ["<exemplars>\nParagraphs this person wrote (style reference only; content is irrelevant):"]
    for i, c in enumerate(exemplars, 1):
        text = c.text.replace(PLACEHOLDER, "[…]")
        parts.append(f'<exemplar n="{i}" role="{c.role}">\n{text}\n</exemplar>')
    parts.append("</exemplars>")
    if pairs:
        parts.append("<rewrites_by_this_person>\nPlain text, then this person's own version of it:")
        for p in pairs:
            parts.append(f"<plain>{p.neutral}</plain>\n<theirs>{p.personal}</theirs>")
        parts.append("</rewrites_by_this_person>")
    return "\n\n".join(parts)


def paragraph_request(pp: PlanParagraph, original_words: int, previous: str | None,
                      next_neutral: str | None) -> str:
    claims = "\n".join(f"- {c.text}" for c in pp.claims)
    keep = "\n".join(f"- {k}" for k in pp.must_keep) or "(none)"
    lo, hi = int(original_words * 0.8), int(original_words * 1.2) + 5
    parts = []
    if previous:
        parts.append(f"<previous_paragraph_already_rewritten>\n{previous}\n</previous_paragraph_already_rewritten>")
    if next_neutral:
        parts.append(f"<next_paragraph_content>\n{next_neutral}\n</next_paragraph_content>")
    parts.append(
        f'<paragraph_to_write role="{pp.role}">\n'
        f"Claims to express (content only; the wording is yours to choose):\n{claims}\n\n"
        f"Must-keep strings:\n{keep}\n\n"
        f"Length: about {lo}-{hi} words.\n"
        f"</paragraph_to_write>\n\n"
        "Write this paragraph from scratch the way this person would: their sentence shapes, their "
        "openers and connectives, their punctuation, their level of formality, their quirks. Do not "
        "keep the claim list's phrasing or order where this person would say it differently."
    )
    return "\n\n".join(parts)


REPAIR = """The rewrite below is missing content or required strings. Revise it so it includes \
everything listed, changing as little else as possible and keeping the same voice. Output only the \
revised paragraph."""


def repair_request(candidate: str, missing_claims: list[str], missing_strings: list[str]) -> str:
    items = [f"- claim: {c}" for c in missing_claims] + [f'- exact string: "{s}"' for s in missing_strings]
    return f"<rewrite>\n{candidate}\n</rewrite>\n\nMissing:\n" + "\n".join(items)
