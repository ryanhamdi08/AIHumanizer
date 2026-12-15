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
6. Output only the rewritten {unit}: no preamble, no quotes around it, no notes."""


def stable_system(profile_sheet: str, unit: str = "paragraph") -> str:
    instructions = INSTRUCTIONS.replace("{unit}", unit)
    return f"{instructions}\n\n<writing_profile>\n{profile_sheet}\n</writing_profile>"


def document_exemplar_block(docs: list[str], pairs: list[ParallelPair]) -> str:
    """Whole documents (or long excerpts) by the person: they carry paragraphing, openings,
    closings and rhythm that single paragraphs do not."""
    parts = ["<writing_samples>\nWhole pieces this person wrote (style reference only; content is irrelevant):"]
    for i, d in enumerate(docs, 1):
        parts.append(f'<sample n="{i}">\n{d.replace(PLACEHOLDER, "[…]")}\n</sample>')
    parts.append("</writing_samples>")
    if pairs:
        parts.append("<rewrites_by_this_person>\nPlain text, then this person's own version of it:")
        for p in pairs:
            parts.append(f"<plain>{p.neutral}</plain>\n<theirs>{p.personal}</theirs>")
        parts.append("</rewrites_by_this_person>")
    return "\n\n".join(parts)


LITE_SYSTEM = "You imitate the writing style of specific authors."


def lite_section_request(original: str, previous: str | None) -> str:
    """Few-shot style request: the draft text itself, no claim list, no statistics."""
    parts = []
    if previous:
        parts.append(f"<previous_section_already_rewritten>\n{previous}\n</previous_section_already_rewritten>")
    parts.append(
        "Rewrite the text below so it reads as if the author of the writing samples wrote it. Keep all of "
        "its content, names, numbers and quotations. Separate paragraphs with a blank line. Output only "
        f"the rewritten text.\n\n<text>\n{original}\n</text>"
    )
    return "\n\n".join(parts)


def section_request(pps: list[PlanParagraph], original_words: int, previous: str | None,
                    genre: str) -> str:
    """Ask for a whole section (all paragraphs between two headings) in one go."""
    lines = []
    for k, pp in enumerate(pps, 1):
        lines.append(f"Paragraph {k} ({pp.role}):")
        lines += [f"- {c.text}" for c in pp.claims]
    keep = sorted({k for pp in pps for k in pp.must_keep})
    keep_s = "\n".join(f"- {k}" for k in keep) or "(none)"
    lo, hi = int(original_words * 0.85), int(original_words * 1.15) + 10
    parts = []
    if previous:
        parts.append(f"<previous_section_already_rewritten>\n{previous}\n</previous_section_already_rewritten>")
    parts.append(
        f'<text_to_write genre="{genre}">\n'
        f"Content to express, grouped by the draft's paragraphs (content only; the wording is yours):\n"
        + "\n".join(lines)
        + f"\n\nMust-keep strings:\n{keep_s}\n\n"
        f"Length: about {lo}-{hi} words in total.\n"
        f"</text_to_write>\n\n"
        "Write this as one piece, from scratch, the way this person would write it: their openings and "
        "closings, how long their paragraphs run, where they break paragraphs, their sentence shapes, "
        "connectives, punctuation, formality and quirks. Keep the content in roughly this order, but "
        "you may merge or split paragraphs the way this person would. Separate paragraphs with a blank line."
    )
    return "\n\n".join(parts)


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


REPAIR = """The rewrite below is missing content or required strings, or adds content that was \
not asked for. Revise it so it includes everything listed and drops anything flagged as added, \
changing as little else as possible and keeping the same voice and paragraph breaks. Output only the \
revised text."""


def repair_request(candidate: str, missing_claims: list[str], missing_strings: list[str],
                   added: list[str] | None = None) -> str:
    items = [f"- claim: {c}" for c in missing_claims] + [f'- exact string: "{s}"' for s in missing_strings]
    out = f"<rewrite>\n{candidate}\n</rewrite>\n\nMissing:\n" + ("\n".join(items) or "(nothing)")
    if added:
        out += "\n\nAdded content to remove:\n" + "\n".join(f"- {a}" for a in added)
    return out
