"""The AI seam (Architecture.md §14, Agents.md §1-2).

AI is the *interface*, never the source of truth. The explanation layer depends on this
``LLMClient`` protocol rather than any vendor SDK, so ``core/`` stays pure and every test
runs offline against a deterministic client. A real adapter (OpenAI / Anthropic / local)
is a thin Phase-6 implementation of the same protocol; nothing above it changes.

``NullLLMClient`` is the default everywhere: it returns an empty string. The deterministic
report renderer never needs it (it templates structured claims), and the NL parser treats
an empty completion as "could not parse" -> a clarifying question, never a guess
(Agents.md §3.1). This keeps the honesty guarantees independent of any model being
configured.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class LLMClient(Protocol):
    """Minimal text-in/text-out contract for the AI edge.

    Implementations must never be relied on for a *decision* (Agents.md §2): the rule
    engine decides; the client only parses NL into structured constraints or paraphrases
    already-labeled, rule-derived claims.
    """

    def complete(self, prompt: str, system: str | None = None) -> str: ...


class NullLLMClient:
    """Offline default: produces no text. Forces honest fallbacks upstream.

    No model configured means NL parsing asks for clarification and report rendering
    uses deterministic templates — never a fabricated answer.
    """

    def complete(self, prompt: str, system: str | None = None) -> str:
        return ""
