"""Normalize a raw ``Measurement`` + config identity into a validated ``BenchmarkRow``.

Single responsibility: attach identity/workload/provenance to a measurement so every
stored row has the uniform shape the retriever and calibrator rely on
(Benchmark_Schema.md §1-2). The row is always ``source = local_benchmark`` and
``confidence = measured`` — a benchmark row is the *only* thing that earns ``measured``
(Data_Model.md §7). No fabrication: the measurement fields are passed through as-is.
"""

from __future__ import annotations

from datetime import UTC, datetime

from ..enums import Quantization, Runtime
from ..schemas import BenchmarkRow
from .measure import Measurement


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def to_benchmark_row(
    measurement: Measurement,
    *,
    model_id: str,
    quant: Quantization,
    runtime: Runtime,
    hardware_id: str,
    context_tokens: int,
    output_tokens: int,
    batch_size: int = 1,
    runtime_version: str | None = None,
    driver_version: str | None = None,
    measured_at: str | None = None,
) -> BenchmarkRow:
    """Build a measured ``BenchmarkRow`` from a measurement and its config identity.

    ``runtime_version`` / ``driver_version`` are part of identity for matching
    (Benchmark_Schema.md §1) and recorded when known; ``measured_at`` defaults to now.
    """
    return BenchmarkRow(
        model_id=model_id,
        quantization=quant,
        runtime=runtime,
        runtime_version=runtime_version,
        hardware_id=hardware_id,
        driver_version=driver_version,
        context_tokens=context_tokens,
        output_tokens=output_tokens,
        batch_size=batch_size,
        ttft_ms=measurement.ttft_ms,
        tokens_per_sec=measurement.tokens_per_sec,
        peak_vram_gb=measurement.peak_vram_gb,
        peak_ram_gb=measurement.peak_ram_gb,
        measured_at=measured_at or _utc_now_iso(),
    )
