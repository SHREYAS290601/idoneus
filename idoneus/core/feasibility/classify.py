"""Fit classifier (Rule_Engine.md §5). Maps a memory estimate to a verdict + reasons.

Deterministic and pure. Classification uses VRAM as the available memory (RAM offload
is a `doctor` operational risk, Phase 3 — not a fit input). The +/- band is what makes
``borderline`` meaningful: a band that straddles the limit is not a confident "fits".
"""

from __future__ import annotations

from ..enums import ConfidenceLabel, FitStatus, ReasonCode
from ..schemas import FitResult, MemoryEstimate


def classify_memory(estimate: MemoryEstimate, available_gib: float) -> FitResult:
    """Classify one estimate against available VRAM (GiB).

    Order matters:
      1. weights alone over VRAM -> does_not_fit (model_weights_exceed_vram);
      2. high band + safety buffer within VRAM -> fits;
      3. even the low band over VRAM -> does_not_fit (kv pushes past headroom);
      4. otherwise the band straddles the limit -> borderline.
    """
    if estimate.weights_gib > available_gib:
        return FitResult(
            status=FitStatus.DOES_NOT_FIT,
            reason_codes=[ReasonCode.MODEL_WEIGHTS_EXCEED_VRAM],
            estimate=estimate,
            available_gib=available_gib,
            confidence=ConfidenceLabel.ESTIMATED,
        )

    if estimate.high_gib + estimate.safety_buffer_gib <= available_gib:
        return FitResult(
            status=FitStatus.FITS,
            estimate=estimate,
            available_gib=available_gib,
            confidence=ConfidenceLabel.ESTIMATED,
        )

    if estimate.low_gib > available_gib:
        return FitResult(
            status=FitStatus.DOES_NOT_FIT,
            reason_codes=[ReasonCode.KV_CACHE_EXCEEDS_REMAINING_MEMORY],
            estimate=estimate,
            available_gib=available_gib,
            confidence=ConfidenceLabel.ESTIMATED,
        )

    return FitResult(
        status=FitStatus.BORDERLINE,
        reason_codes=[ReasonCode.KV_CACHE_EXCEEDS_REMAINING_MEMORY],
        estimate=estimate,
        available_gib=available_gib,
        confidence=ConfidenceLabel.ESTIMATED,
    )
