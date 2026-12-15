"""Meaning gate (§4.5): bidirectional NLI, claim checklist, must-keep strings. A hard filter."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from voice.generate.llm import LLM
from voice.generate.neutralize import PlanParagraph
from voice.models import nli_entailment

NLI_THRESHOLD = 0.5  # provisional; calibrated on human paraphrase pairs in M0/M2


@dataclass
class MeaningResult:
    nli_forward: float = 0.0  # original entails candidate
    nli_backward: float = 0.0  # candidate entails original
    missing_claims: list[str] = field(default_factory=list)
    missing_strings: list[str] = field(default_factory=list)
    added: list[str] = field(default_factory=list)

    @property
    def nli(self) -> float:
        return min(self.nli_forward, self.nli_backward)

    @property
    def passed(self) -> bool:
        return (self.nli >= NLI_THRESHOLD and not self.missing_claims and not self.missing_strings
                and not self.added)

    def reasons(self) -> list[str]:
        r = []
        if self.nli < NLI_THRESHOLD:
            r.append(f"NLI {self.nli:.2f} < {NLI_THRESHOLD}")
        r += [f"missing claim: {c}" for c in self.missing_claims]
        r += [f"missing string: {s}" for s in self.missing_strings]
        r += [f"added content: {a}" for a in self.added]
        return r


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    s = s.replace("—", "-").replace("–", "-")
    return re.sub(r"\s+", " ", s).strip().lower()


def missing_strings(candidate: str, must_keep: list[str]) -> list[str]:
    c = _norm(candidate)
    return [k for k in must_keep if _norm(k) not in c]


def _split_sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


WHOLE_MAX_WORDS = 300  # premise + hypothesis must fit the NLI model's 512-token input


def nli_scores(original: str, candidates: list[str]) -> list[tuple[float, float]]:
    """Bidirectional entailment (forward: original entails candidate; backward: the reverse)."""
    return [(_directional(original, c), _directional(c, original)) for c in candidates]


def _directional(premise: str, hypothesis: str) -> float:
    """Whole-text entailment when both fit the model. Otherwise each hypothesis sentence is scored
    against its best-matching window of premise sentences, and the scores are averaged.

    Not a minimum over sentences: single-sentence NLI misfires on faithful paraphrases often enough
    that one bad call would sink a whole paragraph."""
    if len(premise.split()) + len(hypothesis.split()) <= WHOLE_MAX_WORDS:
        return float(nli_entailment([premise], [hypothesis])[0])
    p_sents = _split_sentences(premise)
    h_sents = _split_sentences(hypothesis)
    windows = [" ".join(p_sents[i : i + 4]) for i in range(0, max(1, len(p_sents) - 3), 2)] or [premise]
    scores = []
    for h in h_sents:
        probs = nli_entailment(windows, [h] * len(windows))
        scores.append(float(probs.max()))
    return float(sum(scores) / len(scores)) if scores else 0.0


class ClaimVerdict(BaseModel):
    candidate: int = Field(description="Candidate number as given.")
    missing_claim_ids: list[str] = Field(description="Ids of claims not stated or clearly implied.")
    added_content: list[str] = Field(
        description="Facts, examples, or opinions the candidate asserts that no claim supports. "
        "Ignore pure style (tone, emphasis, transitions)."
    )


class ClaimCheck(BaseModel):
    verdicts: list[ClaimVerdict]


CHECK_SYSTEM = """You check rewrites for meaning preservation. For each candidate, list the ids of \
claims it fails to state or clearly imply, and any substantive content it adds that the claims do \
not support. Differences in tone, word choice, sentence order, or emphasis are fine and must not be \
reported. Be strict about facts, numbers, scope, hedges ("some" vs "all"), and negation."""


def check_claims(llm: LLM, pp: PlanParagraph, candidates: list[str]) -> list[ClaimVerdict | None]:
    """One checklist call for all candidates. If it fails (e.g. the JSON runs away until the token
    cap, seen on very repetitive text), each candidate is checked alone; a candidate whose check
    still fails gets None and is judged on NLI and must-keep strings only."""
    from voice.generate.llm import LLMError

    claims = "\n".join(f"{c.id}: {c.text}" for c in pp.claims)

    def ask(cs: list[tuple[int, str]]) -> dict[int, ClaimVerdict]:
        cands = "\n\n".join(f"<candidate n=\"{i}\">\n{c}\n</candidate>" for i, c in cs)
        res = llm.structured(CHECK_SYSTEM, f"<claims>\n{claims}\n</claims>\n\n{cands}", ClaimCheck, step="check",
                             max_tokens=1500 + 1000 * len(cs))
        return {v.candidate: v for v in res.verdicts}

    try:
        by_n = ask(list(enumerate(candidates)))
    except LLMError:
        by_n = {}
        for i, c in enumerate(candidates):
            try:
                by_n.update({k: v for k, v in ask([(i, c)]).items() if k == i})
            except LLMError:
                by_n[i] = None
    return [by_n[i] if i in by_n else ClaimVerdict(candidate=i, missing_claim_ids=[], added_content=[])
            for i in range(len(candidates))]


def evaluate(llm: LLM | None, pp: PlanParagraph, original: str, candidates: list[str]) -> list[MeaningResult]:
    nli = nli_scores(original, candidates)
    verdicts = check_claims(llm, pp, candidates) if llm is not None else [None] * len(candidates)
    claim_text = {c.id: c.text for c in pp.claims}
    out = []
    for cand, (f, b), v in zip(candidates, nli, verdicts):
        r = MeaningResult(nli_forward=f, nli_backward=b, missing_strings=missing_strings(cand, pp.must_keep))
        if v is not None:
            r.missing_claims = [claim_text.get(i, i) for i in v.missing_claim_ids if i in claim_text]
            r.added = v.added_content
        out.append(r)
    return out
