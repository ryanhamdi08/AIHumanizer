"""Settings, read from environment variables prefixed VOICE_ (or a .env file)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="VOICE_", env_file=".env", extra="ignore")

    # Where person stores live. Outside the repo by default so personal writing is never committed.
    home: Path = Path.home() / ".voice"

    # LLM provider: "deepseek" or "anthropic" (local MLX arrives in M3).
    provider: str = "deepseek"
    local_only: bool = False  # True: never send text to an API
    deepseek_api_key: str | None = Field(default=None, validation_alias="DEEPSEEK_API_KEY")

    # Model per step; None = the provider's default (see voice/generate/llm.py DEFAULT_MODELS).
    model_generate: str | None = None
    model_neutralize: str | None = None
    model_check: str | None = None
    # Reasoning effort per step: none | low | medium | high. DeepSeek: "none" = non-thinking mode
    # (faster, cheaper, honours temperature). Claude: "none" is treated as "low".
    effort_generate: str = "none"
    effort_neutralize: str = "none"
    effort_check: str = "low"

    # Rewrite pipeline
    n_candidates: int = 3  # prompt variants per paragraph
    n_exemplars: int = 5  # exemplar paragraphs per prompt (para mode)
    n_exemplar_docs: int = 4  # sample documents per prompt (doc mode)
    mode: str = "collage"  # collage | para | doc | both (see voice/generate/compose.py, voice/collage/)
    collage_options_per_claim: int = 8
    # Collage sections where fewer than this share of sentences come from the person's writing are
    # redone in doc mode (restating the plan in plain words would be the worst of both).
    collage_min_own: float = 0.2  # collage mode: own sentences offered per content point
    # Section prompt in doc mode: full (profile sheet + rules + claim list) or lite (writing samples
    # + the draft text itself, as in the few-shot baseline; meaning is still gated afterwards)
    prompt: str = "full"
    # Doc mode sample choice: typical (style-central, diverse, off-topic) or random whole documents
    exemplar_select: str = "typical"
    max_section_words: int = 650  # doc mode: longer runs of paragraphs are split into pieces
    max_copy_span: int = 8  # tokens; longer verbatim spans from the corpus are penalized

    # Profile
    elicited_weight: float = 0.5
    holdout_fraction: float = 0.2

    # Local models (judges, embeddings)
    style_model: str = "StyleDistance/styledistance"
    semantic_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    nli_model: str = "cross-encoder/nli-deberta-v3-base"
    device: str = "mps"

    def person_dir(self, person: str) -> Path:
        d = self.home / "people" / person
        d.mkdir(parents=True, exist_ok=True)
        return d


@lru_cache
def get_settings() -> Settings:
    return Settings()
