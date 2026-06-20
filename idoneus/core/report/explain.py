"""Feasibility / doctor explainer (Agents.md §3.3): rule outputs -> labeled Claims.

Deterministic, no AI. Each reason code maps to fixed plain-language text, and every
emitted ``Claim`` carries the label its source already determined — the explainer never
introduces a new number or upgrades a label. Memory is always rendered as a hedged range
(never a bare point) so it passes the auditor by construction. The optional AI paraphrase
happens later, in the renderer, and is re-audited.
"""

from __future__ import annotations

from ..claims import Claim
from ..doctor.results import DoctorResult, RiskStatus
from ..enums import ConfidenceLabel, FitStatus, ReasonCode
from ..recommend.results import RejectedConfig, ScoredConfig
from ..schemas import FitResult

#: Fixed, plain-language text for each machine-readable reason code.
REASON_TEXT: dict[ReasonCode, str] = {
    ReasonCode.MODEL_WEIGHTS_EXCEED_VRAM: "model weights exceed available VRAM",
    ReasonCode.KV_CACHE_EXCEEDS_REMAINING_MEMORY: (
        "the KV-cache at this context overruns the remaining VRAM"
    ),
    ReasonCode.MODEL_FOOTPRINT_EXCEEDS_UNIFIED_MEMORY: (
        "model footprint exceeds available unified memory"
    ),
    ReasonCode.KV_CACHE_EXCEEDS_UNIFIED_MEMORY: (
        "the KV-cache at this context overruns the remaining unified-memory pool"
    ),
    ReasonCode.CONTEXT_EXCEEDS_MODEL_MAX: (
        "the requested context exceeds the model's maximum"
    ),
    ReasonCode.RUNTIME_NOT_COMPATIBLE: (
        "this runtime does not support this quantization"
    ),
    ReasonCode.QUANTIZATION_UNAVAILABLE: (
        "this quantization is not published for this model"
    ),
    ReasonCode.GPU_REQUIRED_ABSENT: (
        "this runtime needs a CUDA GPU, which is unavailable"
    ),
    ReasonCode.UNKNOWN_MODEL_METADATA: "no metadata is available for this model",
    ReasonCode.LATENCY_TARGET_UNVERIFIED: (
        "latency is estimated only; no measured benchmark exists for this config yet"
    ),
    ReasonCode.INSUFFICIENT_BENCHMARK_EVIDENCE: (
        "there is not enough benchmark evidence to be certain"
    ),
}

_FIT_TEXT: dict[FitStatus, str] = {
    FitStatus.FITS: "fits within VRAM with headroom",
    FitStatus.BORDERLINE: "borderline — the estimate band straddles the VRAM limit",
    FitStatus.DOES_NOT_FIT: "does not fit in VRAM",
    FitStatus.UNKNOWN: "cannot be decided from available metadata",
}


def _estimate_claim(fit: FitResult) -> Claim:
    est = fit.estimate
    assert est is not None  # only called when an estimate exists
    kind = "calibrated" if est.calibration_factor is not None else "estimated"
    memory_label = "unified memory" if _uses_unified_memory(fit) else "VRAM"
    text = f"{kind} {memory_label} use {est.low_gib:.1f}–{est.high_gib:.1f} GiB"
    return Claim(text=text, label=ConfidenceLabel.ESTIMATED, backing="rule:memory_estimate")


def _fit_label(status: FitStatus) -> ConfidenceLabel:
    return ConfidenceLabel.UNKNOWN if status is FitStatus.UNKNOWN else ConfidenceLabel.ESTIMATED


def _uses_unified_memory(fit: FitResult) -> bool:
    return "unified memory" in fit.notes


def _fit_text(fit: FitResult) -> str:
    if not _uses_unified_memory(fit):
        return _FIT_TEXT[fit.status]
    return {
        FitStatus.FITS: "fits within unified memory with headroom",
        FitStatus.BORDERLINE: (
            "borderline — the estimate band straddles the unified-memory limit"
        ),
        FitStatus.DOES_NOT_FIT: "does not fit in unified memory",
        FitStatus.UNKNOWN: "cannot be decided from available metadata",
    }[fit.status]


def claims_for_fit(fit: FitResult) -> list[Claim]:
    """Explain a fit verdict + its reasons as labeled claims."""
    label = _fit_label(fit.status)
    claims = [
        Claim(
            text=_fit_text(fit),
            label=label,
            backing=f"rule:fit:{fit.status.value}",
        )
    ]
    if fit.estimate is not None:
        claims.append(_estimate_claim(fit))
    for code in fit.reason_codes:
        claims.append(
            Claim(text=REASON_TEXT[code], label=label, backing=code.value)
        )
    return claims


def claims_for_scored(scored: ScoredConfig) -> list[Claim]:
    """Explain a ranked winner: fit + quality + evidence + (hedged) latency."""
    claims = claims_for_fit(scored.fit)
    claims.append(
        Claim(
            text=scored.quality_reason,
            label=scored.quality_label,
            backing="heuristic:task_quality",
        )
    )
    claims.append(
        Claim(
            text=_confidence_text(scored.benchmark_confidence, scored.evidence.note),
            label=scored.benchmark_confidence,
            backing=scored.evidence.note or f"evidence:{scored.evidence.grade.value}",
        )
    )
    if scored.latency_status is ReasonCode.LATENCY_TARGET_UNVERIFIED:
        claims.append(
            Claim(
                text=(
                    "estimated to meet the latency target; "
                    "run `idoneus benchmark` to verify"
                ),
                label=ConfidenceLabel.ESTIMATED,
                backing=ReasonCode.LATENCY_TARGET_UNVERIFIED.value,
            )
        )
    return claims


def claim_for_rejection(rejection: RejectedConfig) -> Claim:
    """One claim summarizing why a config was rejected (always carries a reason)."""
    reasons = "; ".join(REASON_TEXT[c] for c in rejection.reason_codes)
    label = _fit_label(rejection.status)
    # Engine guarantees a reason for any non-fit; guard the contract defensively anyway.
    backing = rejection.reason_codes[0].value if rejection.reason_codes else "rule:rejected"
    return Claim(text=reasons or "rejected", label=label, backing=backing)


def claims_for_doctor(result: DoctorResult) -> list[Claim]:
    """Explain each operational risk finding as a labeled claim with its fix."""
    claims: list[Claim] = []
    for finding in result.findings:
        text = f"[{finding.status.value}] {finding.reason}"
        if finding.status is not RiskStatus.PASS and finding.fix:
            text += f" — fix: {finding.fix}"
        claims.append(
            Claim(text=text, label=finding.confidence, backing=f"doctor:{finding.name.value}")
        )
    return claims


def _confidence_text(label: ConfidenceLabel, note: str) -> str:
    base = {
        ConfidenceLabel.MEASURED: "backed by a measured benchmark on this hardware",
        ConfidenceLabel.DERIVED_FROM_SIMILAR_BENCHMARK: (
            "derived from a similar measured benchmark"
        ),
        ConfidenceLabel.ESTIMATED: "estimated from rules; no measured benchmark yet",
        ConfidenceLabel.UNKNOWN: "confidence unknown",
    }[label]
    return f"{base} ({note})" if note else base
