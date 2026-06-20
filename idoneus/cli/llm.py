"""Resolve optional LLM clients for CLI edge features such as ``recommend --text``."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from ..core.ai.client import LLMClient, NullLLMClient

_DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"


class OllamaLLMClient:
    """Small Ollama adapter for NL parsing/paraphrasing edges."""

    def __init__(self, model: str, host: str | None = None) -> None:
        self.model = model
        self.host = (host or os.environ.get("OLLAMA_HOST", _DEFAULT_OLLAMA_HOST)).rstrip("/")

    def complete(self, prompt: str, system: str | None = None) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "system": system or "",
            "stream": False,
            "format": "json",
        }
        req = urllib.request.Request(
            f"{self.host}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
            return ""
        return str(data.get("response") or "")


def resolve_llm_client() -> LLMClient:
    """Return the configured LLM client, or Null when no provider is configured."""
    provider = os.environ.get("IDONEUS_LLM", "").strip().lower()
    if provider in ("", "null", "none"):
        return NullLLMClient()
    if provider == "ollama":
        model = os.environ.get("IDONEUS_LLM_MODEL")
        if not model:
            raise ValueError("IDONEUS_LLM_MODEL is required when IDONEUS_LLM=ollama")
        return OllamaLLMClient(model=model)
    raise ValueError("unknown IDONEUS_LLM; use 'ollama' or leave it unset")
