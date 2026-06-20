"""Unified-memory feasibility classifier for Apple Silicon.

Apple Silicon uses one memory pool shared by CPU, GPU, and the OS. This module reuses
the same deterministic memory estimate as the discrete-GPU path, but classifies it
against ``unified_memory_gb`` and emits reason codes/copy that do not pretend the
machine has discrete VRAM.
"""

from __future__ import annotations

from ..enums import ConfidenceLabel, FitStatus, ReasonCode
from ..schemas import FitResult, MemoryEstimate


def _overflow_reason(estimate: MemoryEstimate, available_gib: float) -> ReasonCode:
    band_ratio = estimate.high_gib / estimate.point_gib
    footprint_point = estimate.point_gib - estimate.kv_cache_gib
    footprint_high = footprint_point * band_ratio
    if footprint_high + estimate.safety_buffer_gib <= available_gib:
        return ReasonCode.KV_CACHE_EXCEEDS_UNIFIED_MEMORY
    return ReasonCode.MODEL_FOOTPRINT_EXCEEDS_UNIFIED_MEMORY


def classify_unified_memory(
    estimate: MemoryEstimate, unified_memory_gib: float
) -> FitResult:
    """Classify an estimate against an Apple unified-memory pool."""

    def result(status: FitStatus, reasons: list[ReasonCode] | None = None) -> FitResult:
        return FitResult(
            status=status,
            reason_codes=reasons or [],
            estimate=estimate,
            available_gib=unified_memory_gib,
            confidence=ConfidenceLabel.ESTIMATED,
            notes="unified memory estimate; not discrete GPU VRAM",
        )

    if estimate.weights_gib > unified_memory_gib:
        return result(
            FitStatus.DOES_NOT_FIT,
            [ReasonCode.MODEL_FOOTPRINT_EXCEEDS_UNIFIED_MEMORY],
        )

    if estimate.high_gib + estimate.safety_buffer_gib <= unified_memory_gib:
        return result(FitStatus.FITS)

    reason = _overflow_reason(estimate, unified_memory_gib)
    if estimate.low_gib > unified_memory_gib:
        return result(FitStatus.DOES_NOT_FIT, [reason])
    return result(FitStatus.BORDERLINE, [reason])
