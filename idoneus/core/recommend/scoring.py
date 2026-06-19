"""Scoring: the configurable weighted sum over deterministic signals (Rule_Engine §7).

Each raw signal is normalized to [0, 1] so the pinned weights are interpretable, then
combined into a single score with a per-term breakdown (kept for the explainer). No
signal is invented: every term traces to a ``FitResult``, the labeled quality heuristic,
or the evidence lookup. Three terms (latency, cost, complexity) are 0.0 by design this
phase (see ``weights.py``) — honest inertness, not a fabricated number. Pure, no AI.
"""

from __future__ import annotations

from ..constraints.models import RecommendationConstraints
from ..enums import FitStatus, ReasonCode
from ..evidence.provider import EvidenceMatch
from .quality import quality_signal
from .results import Candidate, ScoredConfig
from .weights import (
    BENCHMARK_CONFIDENCE_SCORE,
    MEMORY_FIT_BORDERLINE,
    MEMORY_FIT_FITS_FLOOR,
    ScoringWeights,
)


def memory_fit_signal(candidate: Candidate) -> float:
    """[0,1] from the fit verdict: fits scales by VRAM headroom; borderline is anchored."""
    fit = candidate.fit
    if fit.status is FitStatus.BORDERLINE:
        return MEMORY_FIT_BORDERLINE
    if fit.status is FitStatus.FITS and fit.estimate is not None and fit.available_gib:
        headroom = (fit.available_gib - fit.estimate.high_gib) / fit.available_gib
        headroom = min(1.0, max(0.0, headroom))
        return MEMORY_FIT_FITS_FLOOR + (1.0 - MEMORY_FIT_FITS_FLOOR) * headroom
    return 0.0  # pragma: no cover - non-feasible candidates are not scored


def benchmark_signal(evidence: EvidenceMatch) -> float:
    return BENCHMARK_CONFIDENCE_SCORE[evidence.confidence]


def uncertainty_penalty_signal(evidence: EvidenceMatch) -> float:
    """Grows as evidence thins (Rule_Engine §7). Uniform under the Null provider today."""
    return 1.0 - benchmark_signal(evidence)


def score_candidate(
    candidate: Candidate,
    constraints: RecommendationConstraints,
    evidence: EvidenceMatch,
    weights: ScoringWeights,
) -> ScoredConfig:
    """Score one feasible candidate into a ranked ``ScoredConfig`` with a breakdown."""
    quality = quality_signal(candidate.model, candidate.quant, constraints.task)

    mem = memory_fit_signal(candidate)
    bench = benchmark_signal(evidence)
    unc = uncertainty_penalty_signal(evidence)

    # Inert-by-design signals this phase (documented in weights.py).
    latency = 0.0
    cost = 0.0
    complexity = 0.0
    runtime_compat = 1.0  # feasible => compatible (incompatible configs are rejected)

    breakdown = {
        "memory_fit": weights.memory_fit * mem,
        "benchmark_confidence": weights.benchmark_confidence * bench,
        "quality": weights.quality * quality.score,
        "latency": weights.latency * latency,
        "runtime_compat": weights.runtime_compat * runtime_compat,
        "cost": weights.cost * cost,
        "uncertainty_penalty": -weights.uncertainty_penalty * unc,
        "complexity_penalty": -weights.complexity_penalty * complexity,
    }
    score = sum(breakdown.values())

    latency_status = (
        ReasonCode.LATENCY_TARGET_UNVERIFIED
        if constraints.latency_target_s is not None
        else None
    )

    return ScoredConfig(
        model_id=candidate.model.model_id,
        quant=candidate.quant,
        runtime=candidate.runtime,
        hardware_id=candidate.hardware_id,
        context_tokens=candidate.context_tokens,
        batch_size=candidate.batch_size,
        fit=candidate.fit,
        score=score,
        score_breakdown=breakdown,
        quality_label=quality.label,
        quality_reason=quality.reason,
        benchmark_confidence=evidence.confidence,
        evidence=evidence,
        latency_status=latency_status,
        notes=candidate.fit.notes,
    )
