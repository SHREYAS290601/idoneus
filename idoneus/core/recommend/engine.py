"""Recommendation engine — orchestrates the §1 pipeline into a ranked result.

    generate candidates -> evidence lookup -> score -> rank -> top-3 + rejections

Pure and AI-free (Rule_Engine.md §9). The evidence provider and weights are injected so
the same engine serves the MVP (Null provider, all ``estimated``) and Phase 4 (SQLite
provider, ``measured`` upgrades) with no code change. "Hedge the estimate, commit to the
verdict": ranking is decisive, but assumptions carry the honest caveats (latency is
unverified, memory is an uncalibrated estimate).
"""

from __future__ import annotations

from ..constraints.models import RecommendationConstraints
from ..enums import FitStatus
from ..evidence.provider import EvidenceProvider, NullEvidenceProvider
from ..feasibility import constants as fc
from ..schemas import Calibration, HardwareProfile
from .candidates import generate_candidates
from .results import (
    Candidate,
    RecommendationResult,
    RecommendationStatus,
    ScoredConfig,
    rejected_from,
)
from .scoring import score_candidate
from .weights import DEFAULT_WEIGHTS, ScoringWeights

TOP_N = 3


def _status(feasible: list[Candidate], rejected: list[Candidate]) -> RecommendationStatus:
    if feasible:
        return RecommendationStatus.FOUND
    # Nothing fits. If every rejection is an honest unknown, the result is unknown
    # (CLI exit 3); otherwise no feasible configuration exists (CLI exit 2).
    if rejected and all(c.fit.status is FitStatus.UNKNOWN for c in rejected):
        return RecommendationStatus.UNKNOWN
    return RecommendationStatus.NONE_FEASIBLE


def _assumptions(
    constraints: RecommendationConstraints,
    top: list[ScoredConfig],
    calibration: Calibration | None,
) -> list[str]:
    if calibration is not None:
        notes = [
            f"memory is calibrated for this machine (coarse scalar "
            f"x{calibration.correction_factor:.2f}); least reliable at long context",
        ]
    else:
        notes = [
            f"memory is an uncalibrated estimate (+/-{int(fc.MODELING_ERROR * 100)}%); "
            f"run `idoneus calibrate` to tighten it on this machine",
        ]
    if constraints.latency_target_s is not None:
        notes.append(
            f"latency target {constraints.latency_target_s}s is unverified "
            f"(no measured benchmark for these configs yet); estimated only",
        )
    if top and all(
        s.benchmark_confidence.value == "estimated" for s in top
    ):
        notes.append(
            "no measured benchmarks available yet; confidence is 'estimated' "
            "(rules only) for every config",
        )
    return notes


def recommend(
    constraints: RecommendationConstraints,
    hardware: HardwareProfile,
    evidence_provider: EvidenceProvider | None = None,
    weights: ScoringWeights | None = None,
    calibration: Calibration | None = None,
    top_n: int = TOP_N,
) -> RecommendationResult:
    """Rank feasible configs for the constraints; return top-N + reasoned rejections.

    An optional ``calibration`` sharpens every candidate's estimate (Rule_Engine.md §4);
    the confidence label is unaffected (only a measured row earns ``measured``).
    """
    provider = evidence_provider if evidence_provider is not None else NullEvidenceProvider()
    weights = weights if weights is not None else DEFAULT_WEIGHTS

    pool = generate_candidates(constraints, hardware, calibration)

    scored: list[ScoredConfig] = []
    for candidate in pool.feasible:
        evidence = provider.lookup(
            candidate.model.model_id,
            candidate.quant,
            candidate.runtime,
            candidate.hardware_id,
            candidate.context_tokens,
            candidate.batch_size,
        )
        scored.append(score_candidate(candidate, constraints, evidence, weights))

    # Deterministic ranking: score desc, then a stable identity tiebreak.
    scored.sort(key=lambda s: (-s.score, s.model_id, s.quant.value, s.runtime.value))

    top = scored[:top_n]
    return RecommendationResult(
        hardware_id=hardware.hardware_id,
        status=_status(pool.feasible, pool.rejected),
        top=top,
        rejected=[rejected_from(c) for c in pool.rejected],
        assumptions=_assumptions(constraints, top, calibration),
    )
