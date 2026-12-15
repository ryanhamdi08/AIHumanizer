"""LLM access, behind one small interface (`text`, `structured`, `usage`).

Providers (set VOICE_PROVIDER):
- "deepseek"  DeepSeek API via the OpenAI SDK. Needs DEEPSEEK_API_KEY. Text goes to DeepSeek's servers.
- "anthropic" Claude via the Anthropic SDK. Needs `ant auth login` or ANTHROPIC_API_KEY. A Claude
              Pro/Max subscription does not include API access; the API is billed separately.
- local MLX models arrive in M3.

Each pipeline step ("generate", "neutralize", "check") picks its model from settings, or from the
provider's defaults below.
"""

from __future__ import annotations

import threading

import json
import os
import time
from dataclasses import dataclass, field
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from voice.config import get_settings

T = TypeVar("T", bound=BaseModel)

STEPS = ("generate", "neutralize", "check")

# Default model per step, per provider.
DEFAULT_MODELS = {
    "anthropic": {"generate": "claude-opus-5-5", "neutralize": "claude-opus-5-5", "check": "claude-opus-5-5"},
    "deepseek": {"generate": "deepseek-flash", "neutralize": "deepseek-flash", "check": "deepseek-flash"},
}

# $ per million tokens: (input cache miss, input cache hit, output).
# DeepSeek: peak-hour prices (off-peak is half), from api-docs.deepseek.com/quick_start/pricing (2026-12-14).
PRICES = {
    "claude-opus-5-5": (4.0, 0.40, 20.0),
    "claude-sonnet-5-5": (2.0, 0.10, 10.0),
    "claude-haiku-5-5": (0.10, 0.01, 0.50),
    "deepseek-flash": (0.30, 0.006, 1.20),
    "deepseek-v4-pro": (1.32, 0.044, 3.96),
}


class LLMError(RuntimeError):
    pass


_USAGE_LOCK = threading.Lock()


@dataclass
class Usage:
    input_tokens: int = 0  # uncached input
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    calls: int = 0
    seconds: float = 0.0
    by_model: dict = field(default_factory=dict)  # model -> [miss, hit, out, write]

    def add(self, model: str, miss: int, hit: int, out: int, seconds: float, write: int = 0) -> None:
        with _USAGE_LOCK:
            self._add(model, miss, hit, out, seconds, write)

    def _add(self, model: str, miss: int, hit: int, out: int, seconds: float, write: int) -> None:
        self.calls += 1
        self.seconds += seconds
        self.input_tokens += miss
        self.cache_read_tokens += hit
        self.output_tokens += out
        self.cache_write_tokens += write
        m = self.by_model.setdefault(model, [0, 0, 0, 0])
        for i, v in enumerate((miss, hit, out, write)):
            m[i] += v

    def cost(self) -> float:
        total = 0.0
        for model, (miss, hit, out, write) in self.by_model.items():
            p_miss, p_hit, p_out = PRICES.get(model, (4.0, 0.4, 20.0))
            total += (miss * p_miss + hit * p_hit + out * p_out + write * p_miss * 1.25) / 1e6
        return total


class LLM:
    """Interface. `system` may be a string or a list of {"type": "text", "text": ...} blocks."""

    usage: Usage

    def text(self, system, user: str, step: str = "generate", variant: int = 0) -> str:
        raise NotImplementedError

    def structured(self, system, user: str, schema: type[T], step: str = "check", variant: int = 0,
                   max_tokens: int | None = None) -> T:
        """`variant` varies sampling across candidates where the provider allows it."""
        raise NotImplementedError


def get_llm() -> LLM:
    s = get_settings()
    if s.local_only:
        raise LLMError("Local-only mode needs the MLX provider (milestone M3). Unset VOICE_LOCAL_ONLY.")
    if s.provider == "deepseek":
        return DeepSeekLLM()
    if s.provider == "anthropic":
        return AnthropicLLM()
    raise LLMError(f"Unknown provider '{s.provider}'. Use 'deepseek' or 'anthropic'.")


def model_for(step: str, provider: str | None = None) -> str:
    s = get_settings()
    provider = provider or s.provider
    override = getattr(s, f"model_{step}", None)
    return override or DEFAULT_MODELS[provider][step]


def flatten_system(system) -> str:
    if isinstance(system, str):
        return system
    return "\n\n".join(b["text"] for b in system)


def cached_system(stable: str, extra: str = "") -> list[dict]:
    """System prompt with a cache breakpoint after the stable part (profile sheet, exemplars).
    Anthropic uses the breakpoint; DeepSeek caches shared prefixes automatically."""
    blocks = [{"type": "text", "text": stable, "cache_control": {"type": "ephemeral"}}]
    if extra:
        blocks.append({"type": "text", "text": extra})
    return blocks


def _json_instructions(schema: type[BaseModel]) -> str:
    return (
        "\n\nRespond with a single JSON object, and nothing else, that matches this JSON schema:\n"
        + json.dumps(schema.model_json_schema(), indent=1)
    )


# --- DeepSeek ---------------------------------------------------------------------------


class DeepSeekLLM(LLM):
    BASE_URL = "https://api.deepseek.com"

    def __init__(self):
        from openai import OpenAI

        import openai

        key = os.environ.get("DEEPSEEK_API_KEY") or get_settings().deepseek_api_key
        if not key:
            raise LLMError("DEEPSEEK_API_KEY is not set. Create a key at platform.deepseek.com and "
                           "export it, or put DEEPSEEK_API_KEY=... in a .env file in this folder.")
        self.openai = openai
        self.client = OpenAI(api_key=key, base_url=self.BASE_URL, max_retries=3)
        self.usage = Usage()

    def _thinking(self, step: str) -> dict:
        s = get_settings()
        effort = getattr(s, f"effort_{step}", "none")
        if effort in ("none", "", None):
            return {"extra_body": {"thinking": {"type": "disabled"}}}
        # DeepSeek accepts low | high | max.
        effort = {"medium": "high", "xhigh": "max"}.get(effort, effort)
        return {"reasoning_effort": effort, "extra_body": {"thinking": {"type": "enabled"}}}

    def _call(self, step: str, messages: list, **kw):
        model = model_for(step)
        t0 = time.time()
        try:
            resp = self.client.chat.completions.create(model=model, messages=messages, stream=False, **kw)
        except self.openai.AuthenticationError as e:
            raise LLMError("DeepSeek rejected the API key (DEEPSEEK_API_KEY).") from e
        except self.openai.RateLimitError as e:
            raise LLMError("DeepSeek rate limit or insufficient balance (HTTP 429/402).") from e
        except self.openai.APIStatusError as e:
            raise LLMError(f"DeepSeek API error {e.status_code}: {e.message}") from e
        except self.openai.APIConnectionError as e:
            raise LLMError("Could not reach the DeepSeek API (network).") from e
        u = resp.usage
        hit = getattr(u, "prompt_cache_hit_tokens", 0) or 0
        miss = getattr(u, "prompt_cache_miss_tokens", None)
        if miss is None:
            miss = (u.prompt_tokens or 0) - hit
        self.usage.add(model, miss, hit, u.completion_tokens or 0, time.time() - t0)
        choice = resp.choices[0]
        if choice.finish_reason == "length":
            raise LLMError(f"DeepSeek response was cut off (max_tokens, step={step}, {u.completion_tokens} tokens out).")
        return (choice.message.content or "").strip()

    def text(self, system, user: str, step: str = "generate", variant: int = 0) -> str:
        kw = self._thinking(step)
        if "reasoning_effort" not in kw:
            # Non-thinking mode honours temperature: vary it a little across candidate variants.
            # Kept moderate: higher values produced odd word choices in testing.
            kw["temperature"] = (0.6, 0.75, 0.9)[variant % 3]
        messages = [{"role": "system", "content": flatten_system(system)}, {"role": "user", "content": user}]
        return self._call(step, messages, max_tokens=8000, **kw)

    def structured(self, system, user: str, schema: type[T], step: str = "check", variant: int = 0,
                   max_tokens: int | None = None) -> T:
        messages = [
            {"role": "system", "content": flatten_system(system) + _json_instructions(schema)},
            {"role": "user", "content": user},
        ]
        kw = self._thinking(step)
        if step == "generate" and "reasoning_effort" not in kw:
            kw["temperature"] = (0.6, 0.75, 0.9)[variant % 3]
        last = ""
        for _attempt in range(3):
            raw = self._call(step, messages, response_format={"type": "json_object"},
                             max_tokens=max_tokens or 16000, **kw)
            last = raw
            if raw.strip():
                try:
                    return schema.model_validate_json(raw)
                except ValidationError as e:
                    messages = messages[:2] + [
                        {"role": "assistant", "content": raw},
                        {"role": "user", "content": f"That JSON did not match the schema: {e.errors()[:5]}. "
                                                    "Return the corrected JSON object only."},
                    ]
        raise LLMError(f"DeepSeek did not return valid JSON for {schema.__name__}: {last[:200]!r}")


# --- Anthropic --------------------------------------------------------------------------


class AnthropicLLM(LLM):
    FALLBACK_BETA = "server-side-fallback-2026-07-01"

    def __init__(self):
        import anthropic

        self.anthropic = anthropic
        self.client = anthropic.Anthropic()
        self.usage = Usage()

    def _call(self, step: str, system, messages: list, output_format: type[BaseModel] | None = None):
        s = get_settings()
        model = model_for(step)
        effort = getattr(s, f"effort_{step}", "medium")
        effort = "low" if effort == "none" else effort
        kwargs = {
            "model": model,
            "max_tokens": 16000,
            "system": system,
            "messages": messages,
            "output_config": {"effort": effort},
            "betas": [self.FALLBACK_BETA],
            "fallbacks": "default",
        }
        t0 = time.time()
        try:
            if output_format is not None:
                resp = self.client.beta.messages.parse(output_format=output_format, **kwargs)
            else:
                resp = self.client.beta.messages.create(**kwargs)
        except self.anthropic.AuthenticationError as e:
            raise LLMError("No valid Claude API credentials. Run `ant auth login` or set "
                           "ANTHROPIC_API_KEY (API access is separate from a Claude Pro plan).") from e
        except self.anthropic.RateLimitError as e:
            raise LLMError("Rate limited by the API after retries; try again shortly.") from e
        except self.anthropic.APIStatusError as e:
            raise LLMError(f"API error {e.status_code}: {e.message}") from e
        except self.anthropic.APIConnectionError as e:
            raise LLMError("Could not reach the Claude API (network).") from e
        u = resp.usage
        self.usage.add(resp.model or model, u.input_tokens or 0, getattr(u, "cache_read_input_tokens", 0) or 0,
                       u.output_tokens or 0, time.time() - t0, getattr(u, "cache_creation_input_tokens", 0) or 0)
        if resp.stop_reason == "refusal":
            raise LLMError("The model declined this request.")
        if resp.stop_reason == "max_tokens":
            raise LLMError("Response hit max_tokens; increase it.")
        return resp

    def text(self, system, user: str, step: str = "generate", variant: int = 0) -> str:
        resp = self._call(step, system, [{"role": "user", "content": user}])
        return "".join(b.text for b in resp.content if b.type == "text").strip()

    def structured(self, system, user: str, schema: type[T], step: str = "check", variant: int = 0,
                   max_tokens: int | None = None) -> T:
        resp = self._call(step, system, [{"role": "user", "content": user}], output_format=schema)
        if resp.parsed_output is None:
            raise LLMError("Structured output could not be parsed.")
        return resp.parsed_output
