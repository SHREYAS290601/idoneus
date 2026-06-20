"""Resolve the active ``Measurer`` from flags or ``IDONEUS_MEASURER``."""

from __future__ import annotations

import os

from ...core.benchmark.measure import Measurer, NullMeasurer
from .ollama import OllamaMeasurer
from .vllm import VllmMeasurer


def resolve_measurer(name: str | None = None) -> Measurer:
    """Return the configured measurer implementation.

    ``IDONEUS_MEASURER`` values:
      - ``null`` (default) — refuse to fabricate measurements
      - ``ollama`` — live timing via the local Ollama HTTP API
      - ``vllm`` — external vLLM benchmark command via IDONEUS_VLLM_BENCH_CMD
    """
    chosen = (name or os.environ.get("IDONEUS_MEASURER", "null")).strip().lower()
    if chosen in ("null", "none", ""):
        return NullMeasurer()
    if chosen == "ollama":
        return OllamaMeasurer()
    if chosen == "vllm":
        return VllmMeasurer()
    raise ValueError(
        f"unknown measurer {chosen!r}; use null, ollama, or vllm "
        f"(or set IDONEUS_MEASURER)"
    )
