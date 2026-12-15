"""DeepSeek provider logic with a mocked OpenAI client (no network)."""

from types import SimpleNamespace

from pydantic import BaseModel

from voice.generate.llm import DeepSeekLLM, Usage


class Out(BaseModel):
    answer: str
    n: int


def _resp(content, finish="stop"):
    usage = SimpleNamespace(prompt_tokens=100, prompt_cache_hit_tokens=60, prompt_cache_miss_tokens=40,
                            completion_tokens=10)
    return SimpleNamespace(choices=[SimpleNamespace(finish_reason=finish, message=SimpleNamespace(content=content))],
                           usage=usage)


def make(replies):
    llm = DeepSeekLLM.__new__(DeepSeekLLM)
    import openai

    llm.openai = openai
    llm.usage = Usage()
    calls = []

    def create(**kw):
        calls.append(kw)
        return _resp(replies.pop(0))

    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return llm, calls


def test_structured_retries_blank_and_invalid():
    llm, calls = make(["   ", '{"answer": "x"}', '{"answer": "x", "n": 2}'])
    out = llm.structured("Check things.", "input", Out, step="check")
    assert out == Out(answer="x", n=2)
    assert len(calls) == 3
    assert calls[0]["response_format"] == {"type": "json_object"}
    assert "JSON schema" in calls[0]["messages"][0]["content"]
    assert llm.usage.cache_read_tokens == 180 and llm.usage.input_tokens == 120


def test_text_uses_non_thinking_with_temperature():
    llm, calls = make(["hello"])
    assert llm.text([{"type": "text", "text": "sys"}], "hi", step="generate", variant=1) == "hello"
    assert calls[0]["extra_body"] == {"thinking": {"type": "disabled"}}
    assert calls[0]["temperature"] == 0.75
    assert calls[0]["model"] == "deepseek-flash"
    assert llm.usage.cost() > 0
