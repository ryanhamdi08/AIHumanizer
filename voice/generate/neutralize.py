"""Neutralize: turn the input document into a plan of claims and plain paraphrases (§4.1).

M1 keeps the input's paragraphing (one plan paragraph per input paragraph). Restructuring the plan
to the person's document habits is M2 (§4.2).
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from voice.generate.llm import LLM
from voice.ingest.clean import find_spans
from voice.schema import Document


class Claim(BaseModel):
    id: str = Field(description="Short id like p2c1 (paragraph 2, claim 1).")
    text: str = Field(description="One atomic claim, request, or point, stated plainly.")


class PlanParagraph(BaseModel):
    index: int = Field(description="Index of the input paragraph this plans, starting at 0.")
    role: Literal["intro", "body", "conclusion"]
    claims: list[Claim]
    neutral_text: str = Field(
        description="Plain paraphrase of the paragraph: same content, no stylistic flourishes, "
        "no rhetorical structure, no transition words beyond what meaning requires."
    )
    must_keep: list[str] = Field(
        default_factory=list,
        description="Exact substrings of the input paragraph that must survive verbatim: names, "
        "numbers, dates, titles, technical terms, quotations, citations.",
    )


class DocumentPlan(BaseModel):
    genre: Literal["essay", "article", "report", "blog", "academic", "other"]
    tone: Literal["formal", "neutral", "casual"]
    paragraphs: list[PlanParagraph]


SYSTEM = """You prepare documents for a rewriting system. You never rewrite style yourself.

For each numbered input paragraph, produce:
- claims: every atomic point the paragraph makes, in order. Include hedges that change meaning \
("probably", "in some cases") inside the claim. Do not add or infer anything.
- neutral_text: a plain paraphrase that keeps all of the content but none of the style. Remove \
rhetorical devices, signposting ("Moreover", "In conclusion", "It's worth noting"), rule-of-three \
lists that exist only for rhythm, summary closers, and em-dash flourishes.
- must_keep: exact substrings that must survive verbatim (names, numbers, dates, titles, \
quotations, citations, technical terms). Copy them character for character from the input.
- role: intro for the first paragraph, conclusion for a closing paragraph that wraps up, else body.

Return one plan paragraph per input paragraph, with the same indices."""


def neutralize(llm: LLM, doc: Document) -> DocumentPlan:
    paras = doc.paragraphs
    numbered = "\n\n".join(f"[{i}] {p.text}" for i, p in enumerate(paras))
    plan = llm.structured(
        SYSTEM,
        f"Document title: {doc.title or '(none)'}\n\nParagraphs:\n\n{numbered}",
        DocumentPlan,
        step="neutralize",
    )
    by_index = {p.index: p for p in plan.paragraphs}
    fixed: list[PlanParagraph] = []
    for i, para in enumerate(paras):
        pp = by_index.get(i)
        if pp is None:  # model skipped a paragraph: fall back to the original text
            pp = PlanParagraph(index=i, role="body", claims=[Claim(id=f"p{i}c1", text=para.text)],
                               neutral_text=para.text)
        # Keep only must_keep strings that really occur in the input, plus detected protected spans.
        keep = [k for k in pp.must_keep if k and k in para.text]
        keep += [para.text[sp.start : sp.end] for sp in find_spans(para.text)]
        keep += re.findall(r"\b\d[\d,.:%/-]*\b", para.text)  # numbers, dates, percentages
        pp = pp.model_copy(update={"index": i, "must_keep": list(dict.fromkeys(keep))})
        fixed.append(pp)
    return plan.model_copy(update={"paragraphs": fixed})
