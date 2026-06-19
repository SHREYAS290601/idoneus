"""Fit classifier (Rule_Engine.md §5). Maps a memory estimate to a verdict + reasons.

Deterministic and pure. Classification uses VRAM as the available memory (RAM offload
is a `doctor` operational risk, Phase 3 — not a fit input). The +/- band is what makes
``borderline`` meaningful: a band that straddles the limit is not a confident "fits".

Reason attribution is honest about the *dominant* cause: a non-fit where the model
would still not fit even with zero KV is blamed on the model footprint
(``model_weights_exceed_vram``); a non-fit that would fit without KV is blamed on KV
(``kv_cache_exceeds_remaining_memory``). The reason code is machine-read by the
explanation/audit layers, so it must not single out KV when KV is negligible.
"""

from __future__ import annotations

from ..enums import ConfidenceLabel, FitStatus, ReasonCode
from ..schemas import FitResult, MemoryEstimate


def _overflow_reason(estimate: MemoryEstimate, available_gib: float) -> ReasonCode:
    """Pick the dominant overflow cause for a non-weight-only rejection/borderline."""
    band_ratio = estimate.high_gib / estimate.point_gib  # = (1 + MODELING_ERROR)
    footprint_point = estimate.point_gib - estimate.kv_cache_gib  # weights + overheads
    footprint_high = footprint_point * band_ratio
    if footprint_high + estimate.safety_buffer_gib <= available_gib:
        # It would fit with zero KV -> KV is what pushes it over.
        return ReasonCode.KV_CACHE_EXCEEDS_REMAINING_MEMORY
    # Over even without KV -> the fixed model+runtime footprint is the cause.
    return ReasonCode.MODEL_WEIGHTS_EXCEED_VRAM


def classify_memory(estimate: MemoryEstimate, available_gib: float) -> FitResult:
    """Classify one estimate against available VRAM (GiB).

    Order matters:
      1. weights alone over VRAM -> does_not_fit (model_weights_exceed_vram);
      2. high band + safety buffer within VRAM -> fits;
      3. even the low band over VRAM -> does_not_fit (dominant cause);
      4. otherwise the band straddles the limit -> borderline (dominant cause).
    """

    def result(status: FitStatus, reasons: list[ReasonCode] | None = None) -> FitResult:
        return FitResult(
            status=status,
            reason_codes=reasons or [],
            estimate=estimate,
            available_gib=available_gib,
            confidence=ConfidenceLabel.ESTIMATED,
        )

    if estimate.weights_gib > available_gib:
        return result(FitStatus.DOES_NOT_FIT, [ReasonCode.MODEL_WEIGHTS_EXCEED_VRAM])

    if estimate.high_gib + estimate.safety_buffer_gib <= available_gib:
        return result(FitStatus.FITS)

    reason = _overflow_reason(estimate, available_gib)
    if estimate.low_gib > available_gib:
        return result(FitStatus.DOES_NOT_FIT, [reason])
    return result(FitStatus.BORDERLINE, [reason])
