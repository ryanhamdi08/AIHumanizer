"""Data model shared across the pipeline (PLAN.md §3.5, §3.6, §5.4)."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

BlockKind = Literal["heading", "paragraph", "quote", "list", "code", "table", "references"]
SpanKind = Literal["quote", "citation", "url", "email", "footnote", "code"]
Genre = Literal["essay", "article", "report", "blog", "academic", "other"]
Role = Literal["intro", "body", "conclusion"]
Register = Literal["formal", "neutral", "casual"]
Source = Literal["imported", "elicited"]


class Span(BaseModel):
    """A protected span inside a block's text: kept verbatim, excluded from style statistics."""

    start: int
    end: int
    kind: SpanKind


class Block(BaseModel):
    kind: BlockKind
    text: str
    level: int = 0  # heading level, list depth
    spans: list[Span] = Field(default_factory=list)
    role: Role | None = None  # explicit paragraph role (trainer answers); else inferred from position


class Document(BaseModel):
    id: str
    path: str = ""
    title: str = ""
    genre: Genre = "other"
    source: Source = "imported"
    timestamp: datetime | None = None
    blocks: list[Block]

    @property
    def paragraphs(self) -> list[Block]:
        return [b for b in self.blocks if b.kind == "paragraph"]

    @property
    def n_words(self) -> int:
        return sum(len(b.text.split()) for b in self.paragraphs)


class Chunk(BaseModel):
    """Retrieval unit: one paragraph or a few merged short ones."""

    id: str
    doc_id: str
    text: str
    role: Role
    formality: Register
    genre: Genre
    source: Source
    n_words: int
    position: int  # paragraph index within the document


class Dist(BaseModel):
    n: int = 0
    mean: float = 0.0
    sd: float = 0.0
    q10: float = 0.0
    q50: float = 0.0
    q90: float = 0.0


class StructureProfile(BaseModel):
    """Long-form habits. M1 fills the measurable parts; LLM-labelled styles arrive in M2."""

    paragraph_len_words: Dist = Dist()
    paragraphs_per_doc: Dist = Dist()
    doc_len_words: Dist = Dist()
    heading_rate: float = 0.0  # per 1k words
    list_rate: float = 0.0  # list items per 1k words
    first_person_rate: float = 0.0  # per 1k words
    question_rate: float = 0.0  # question sentences per 1k words
    intro_len_words: Dist = Dist()
    conclusion_len_words: Dist = Dist()
    # M2 (LLM-labelled), rates over documents
    intro_style: dict[str, float] = Field(default_factory=dict)
    conclusion_style: dict[str, float] = Field(default_factory=dict)
    topic_sentence_rate: float | None = None


class StyleProfile(BaseModel):
    person_id: str
    n_words: int
    n_docs: int
    tier: Literal["S", "M", "L"]

    function_word_rates: dict[str, float]  # per 1k tokens
    top_word_ngrams: dict[str, float]  # per 1k tokens
    char_ngram_rates: dict[str, float]
    posnoise_ngrams: dict[str, float]
    punctuation_rates: dict[str, float]
    contraction_rate: float
    spelling_variant: Literal["US", "UK", "mixed"]

    ttr_by_window: dict[int, float]
    compression_ratio: float

    sentence_len: Dist
    sentence_len_sd_within_para: Dist
    para_openers: dict[str, float]  # share of body paragraphs opening with this token
    casing: dict[str, float]

    structure: StructureProfile
    stat_confidence: dict[str, tuple[float, float]] = Field(default_factory=dict)


class ParallelPair(BaseModel):
    """Neutral text and the person's own version of it (trainer rephrase prompts, post-edits)."""

    neutral: str
    personal: str
    purpose: str = ""
    prompt_type: Literal["rephrase", "edit", "purpose", "bridge", "structure"] = "edit"
    created_at: datetime = Field(default_factory=datetime.now)


class PreferencePair(BaseModel):
    chosen: str
    rejected: str
    context: str = ""
    created_at: datetime = Field(default_factory=datetime.now)
