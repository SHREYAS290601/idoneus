"""NL intent parser: validates to constraints, never guesses, asks when unsure."""

import json

from idoneus.core.ai.client import NullLLMClient
from idoneus.core.constraints.parse import ParseStatus, parse_constraints
from idoneus.core.enums import Task


class CannedClient:
    """Returns a fixed completion regardless of prompt (stands in for a real LLM)."""

    def __init__(self, payload: str):
        self.payload = payload

    def complete(self, prompt: str, system: str | None = None) -> str:
        return self.payload


def _json(**kw) -> CannedClient:
    return CannedClient(json.dumps(kw))


def test_full_request_parses_to_constraints():
    llm = _json(task="coding", context_tokens=16000, latency_target_s=10,
                model_family="qwen")
    res = parse_constraints("fast qwen coding model, 16k ctx, under 10s", llm)
    assert res.status is ParseStatus.PARSED
    assert res.constraints.task is Task.CODING
    assert res.constraints.context_tokens == 16000
    assert res.constraints.model_family == "qwen"
    assert res.constraints.latency_target_s == 10


def test_null_llm_asks_for_clarification_never_guesses():
    res = parse_constraints("something vague", NullLLMClient())
    assert res.status is ParseStatus.NEEDS_CLARIFICATION
    assert res.constraints is None
    assert res.clarifying_question


def test_missing_required_field_asks_not_guesses():
    # Model returned a task but no context — the parser must NOT invent a context.
    res = parse_constraints("a coding model", _json(task="coding"))
    assert res.status is ParseStatus.NEEDS_CLARIFICATION
    assert "context" in res.clarifying_question


def test_invalid_value_degrades_to_clarification():
    res = parse_constraints("translate stuff", _json(task="translation", context_tokens=4096))
    assert res.status is ParseStatus.NEEDS_CLARIFICATION


def test_non_json_completion_asks_for_clarification():
    res = parse_constraints("hello", CannedClient("I think you want a coding model"))
    assert res.status is ParseStatus.NEEDS_CLARIFICATION


def test_json_embedded_in_prose_is_tolerated():
    llm = CannedClient('Sure! {"task": "chat", "context_tokens": 4096} hope that helps')
    res = parse_constraints("chat at 4k", llm)
    assert res.status is ParseStatus.PARSED
    assert res.constraints.task is Task.CHAT


def test_hallucinated_extra_field_is_dropped():
    # An unknown key must be ignored, not crash extra="forbid".
    llm = _json(task="coding", context_tokens=8192, gpu_overclock=True)
    res = parse_constraints("coding 8k", llm)
    assert res.status is ParseStatus.PARSED
    assert res.constraints.context_tokens == 8192


def test_empty_text_asks_for_input():
    res = parse_constraints("   ", _json(task="coding", context_tokens=4096))
    assert res.status is ParseStatus.NEEDS_CLARIFICATION
