"""Ollama-backed ``Measurer`` for live integration testing on consumer GPUs."""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import yaml

from ...core.benchmark.measure import Measurement, MeasurementUnavailable
from ...core.enums import Quantization, Runtime
from ...core.hardware.probe import peak_vram_mib

_DEFAULT_HOST = "http://127.0.0.1:11434"
_CODING_PROMPT = (
    "Write a short Python function that merges two sorted lists into one sorted list.\n"
)


def _ollama_host() -> str:
    return os.environ.get("OLLAMA_HOST", _DEFAULT_HOST).rstrip("/")


def _load_model_tags() -> dict[str, str]:
    path = Path(__file__).with_name("ollama_models.yaml")
    data = yaml.safe_load(path.read_text()) or {}
    return {str(k): str(v) for k, v in data.items()}


def ollama_model_tag(model_id: str) -> str | None:
    override = os.environ.get("IDONEUS_OLLAMA_MODEL")
    if override:
        return override
    return _load_model_tags().get(model_id)


def ollama_reachable(host: str | None = None) -> bool:
    base = (host or _ollama_host()).rstrip("/")
    try:
        with urllib.request.urlopen(f"{base}/api/tags", timeout=3) as resp:
            return resp.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


class OllamaMeasurer:
    """Measure TTFT/tokens/sec/peak VRAM via the local Ollama HTTP API."""

    def __init__(self, host: str | None = None) -> None:
        self.host = (host or _ollama_host()).rstrip("/")

    def measure(
        self,
        model_id: str,
        quant: Quantization,
        runtime: Runtime,
        hardware_id: str,
        context_tokens: int,
        output_tokens: int,
        batch_size: int = 1,
    ) -> Measurement:
        if runtime is not Runtime.OLLAMA:
            raise MeasurementUnavailable(
                f"Ollama measurer only supports runtime=Ollama (got {runtime.value}); "
                f"use a GGUF+Ollama RunConfig for live testing"
            )
        if batch_size != 1:
            raise MeasurementUnavailable("Ollama measurer supports batch_size=1 only")

        tag = ollama_model_tag(model_id)
        if tag is None:
            raise MeasurementUnavailable(
                f"no Ollama model tag for {model_id!r}; set IDONEUS_OLLAMA_MODEL or extend "
                f"idoneus/cli/runtime/ollama_models.yaml"
            )
        if not ollama_reachable(self.host):
            raise MeasurementUnavailable(
                f"Ollama is not reachable at {self.host}; start Ollama or set OLLAMA_HOST"
            )

        peak_mib = [peak_vram_mib() or 0.0]
        stop = threading.Event()

        def _poll_vram() -> None:
            while not stop.is_set():
                used = peak_vram_mib()
                if used is not None and used > peak_mib[0]:
                    peak_mib[0] = used
                stop.wait(0.25)

        poller = threading.Thread(target=_poll_vram, daemon=True)
        poller.start()

        ttft_ms, tokens_per_sec = self._timed_generate(
            tag, context_tokens=context_tokens, output_tokens=output_tokens
        )
        stop.set()
        poller.join(timeout=1.0)

        after = peak_vram_mib()
        if after is not None and after > peak_mib[0]:
            peak_mib[0] = after

        peak_vram_gb = peak_mib[0] / 1024.0 if peak_mib[0] > 0 else None
        return Measurement(
            ttft_ms=ttft_ms,
            tokens_per_sec=tokens_per_sec,
            peak_vram_gb=peak_vram_gb,
        )

    def _timed_generate(
        self, model: str, *, context_tokens: int, output_tokens: int
    ) -> tuple[float, float]:
        payload = {
            "model": model,
            "prompt": _CODING_PROMPT,
            "stream": True,
            "options": {
                "num_predict": output_tokens,
                "num_ctx": context_tokens,
            },
        }
        req = urllib.request.Request(
            f"{self.host}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        started = time.perf_counter()
        first_token_at: float | None = None
        eval_count = 0

        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8").strip()
                    if not line:
                        continue
                    chunk = json.loads(line)
                    if chunk.get("response"):
                        if first_token_at is None:
                            first_token_at = time.perf_counter()
                    if chunk.get("done"):
                        eval_count = int(chunk.get("eval_count") or 0)
                        break
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            raise MeasurementUnavailable(f"Ollama generate failed: {exc}") from exc

        ended = time.perf_counter()
        if first_token_at is None:
            raise MeasurementUnavailable("Ollama returned no tokens")

        ttft_ms = (first_token_at - started) * 1000.0
        gen_seconds = max(ended - first_token_at, 1e-6)
        tokens = max(eval_count, 1)
        tokens_per_sec = tokens / gen_seconds
        return ttft_ms, tokens_per_sec
