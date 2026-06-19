"""Intent Parser (Agents.md §3.1): natural language -> validated RecommendationConstraints.

AI is used *only* to extract structured fields from free text; the rule engine still
decides. The parser is honest by construction:

- it asks the LLM (via the injected seam) for strict JSON of only the fields the user
  actually stated;
- it never fills an unstated constraint with a guess — missing required fields yield a
  single clarifying question, not an invented value (Agents.md §3.1);
- with the default ``NullLLMClient`` (no model configured) it returns
  ``needs_clarification`` rather than fabricating constraints.

The extracted fields are validated through ``RecommendationConstraints`` (extra keys are
dropped first), so a hallucinated field or bad value degrades to a clarifying question,
never a silently-wrong object.
"""

from __future__ import annotations

import json
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, ValidationError

from ..ai.client import LLMClient
from .models import RecommendationConstraints

_KNOWN_FIELDS = frozenset(RecommendationConstraints.model_fields)

_SYSTEM = (
    "Extract LLM-serving constraints from the user's text as STRICT JSON. "
    "Allowed keys: task (one of coding|reasoning|chat|summarizing), context_tokens "
    "(int), output_tokens (int), latency_target_s (number), model_family (string), "
    "batch_size (int), deployment (local). Include ONLY values the user explicitly "
    "states; OMIT anything not stated. Do not guess. Output JSON only."
)


class ParseStatus(StrEnum):
    PARSED = "parsed"
    NEEDS_CLARIFICATION = "needs_clarification"


class ParseResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    status: ParseStatus
    constraints: RecommendationConstraints | None = None
    clarifying_question: str | None = None


def _needs(question: str) -> ParseResult:
    return ParseResult(status=ParseStatus.NEEDS_CLARIFICATION, clarifying_question=question)


def _extract_json(raw: str) -> dict | None:
    raw = raw.strip()
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        # Tolerate a JSON object embedded in surrounding prose.
        start, end = raw.find("{"), raw.rfind("}")
        if start == -1 or end <= start:
            return None
        try:
            data = json.loads(raw[start : end + 1])
        except json.JSONDecodeError:
            return None
    return data if isinstance(data, dict) else None


def parse_constraints(text: str, llm: LLMClient) -> ParseResult:
    """Parse free-text constraints into a validated object, or ask one question."""
    if not text.strip():
        return _needs("Describe what you want to run, e.g. the model, task, and context.")

    data = _extract_json(llm.complete(prompt=text, system=_SYSTEM))
    if data is None:
        return _needs(
            "I couldn't parse that. Try flags, e.g. "
            "`--task coding --context 16000` (or rephrase the request)."
        )

    # Drop any field the model invented; never accept keys outside the contract.
    fields = {k: v for k, v in data.items() if k in _KNOWN_FIELDS}

    missing = [f for f in ("task", "context_tokens") if f not in fields]
    if missing:
        return _needs(
            f"Please state the {' and '.join(missing)} "
            f"(e.g. --task coding --context 16000)."
        )

    try:
        constraints = RecommendationConstraints(**fields)
    except ValidationError as exc:
        bad = ", ".join(str(e["loc"][0]) for e in exc.errors())
        return _needs(f"That value isn't valid for: {bad}. Please restate it.")

    return ParseResult(status=ParseStatus.PARSED, constraints=constraints)
