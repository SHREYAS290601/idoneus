"""The measurement seam (Benchmark_Schema.md §2, Agents.md §3.4).

Actually running a model — warm up, time-to-first-token, steady-state tokens/sec, peak
VRAM/RAM — needs a GPU and an installed runtime, which is environment-bound and cannot
run offline. So measurement is injected behind a ``Measurer`` protocol. This milestone
ships ``NullMeasurer``, which **raises** rather than fabricating numbers (no benchmark
ran, so there is no evidence — Benchmark_Schema.md §6). A real vLLM/llama.cpp runner is
a Phase-6 implementation of the same protocol; the store/parser/calibrate code above it
does not change.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from ..enums import Quantization, Runtime


class Measurement(BaseModel):
    """Raw results of one benchmark run, before identity is attached (parser does that)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ttft_ms: float | None = None
    tokens_per_sec: float | None = None
    peak_vram_gb: float | None = None
    peak_ram_gb: float | None = None


class MeasurementUnavailable(RuntimeError):
    """Raised when no measurement can be produced (rather than inventing one)."""


@runtime_checkable
class Measurer(Protocol):
    """Runs a config + workload and returns a ``Measurement`` (Benchmark_Schema.md §2)."""

    def measure(
        self,
        model_id: str,
        quant: Quantization,
        runtime: Runtime,
        hardware_id: str,
        context_tokens: int,
        output_tokens: int,
        batch_size: int = 1,
    ) -> Measurement: ...


class NullMeasurer:
    """The MVP measurer: no runtime execution available, so it refuses to guess.

    Honesty over convenience — a missing benchmark is `unknown`/`estimated`, never a
    plausible-looking number. A real GPU runner implements ``Measurer`` in Phase 6.
    """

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
        raise MeasurementUnavailable(
            "no runtime execution available in this environment; run on a GPU host "
            "with the runtime installed (Phase 6), or ingest an externally measured row"
        )
