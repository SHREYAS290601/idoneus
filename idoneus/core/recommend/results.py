"""Output shapes for the recommendation engine (kept out of the §6 schemas contract).

``Candidate`` is the workhorse the pipeline carries (identity + the deterministic
``FitResult``). Winners are scored into ``ScoredConfig``; everything non-feasible becomes
a ``RejectedConfig`` that *always* carries the machine-readable reason codes from its
``FitResult`` (Evaluation.md §3: "every rejected config carries a reason code").
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from ..enums import (
    ConfidenceLabel,
    FitStatus,
    Quantization,
    ReasonCode,
    Runtime,
)
from ..evidence.provider import EvidenceMatch
from ..schemas import FitResult, ModelMetadata


class _Out(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Candidate(_Out):
    """One (model, quant, runtime, hardware, workload) with its deterministic verdict."""

    model: ModelMetadata
    quant: Quantization
    runtime: Runtime
    hardware_id: str
    context_tokens: int
    batch_size: int
    fit: FitResult

    @property
    def is_feasible(self) -> bool:
        # Only fits/borderline are rankable; does_not_fit/unknown are rejections.
        return self.fit.status in (FitStatus.FITS, FitStatus.BORDERLINE)


class CandidatePool(_Out):
    """Partitioned generation output: rankable winners vs reasoned rejections."""

    feasible: list[Candidate]
    rejected: list[Candidate]


class RejectedConfig(_Out):
    """A non-feasible candidate, surfaced with its reasons (never reasonless)."""

    model_id: str
    quant: Quantization
    runtime: Runtime
    status: FitStatus
    reason_codes: list[ReasonCode]


def rejected_from(candidate: Candidate) -> RejectedConfig:
    return RejectedConfig(
        model_id=candidate.model.model_id,
        quant=candidate.quant,
        runtime=candidate.runtime,
        status=candidate.fit.status,
        reason_codes=list(candidate.fit.reason_codes),
    )


class RecommendationStatus(StrEnum):
    """Maps to CLI exit codes later (CLI_Design.md §2): 0 / 2 / 3."""

    FOUND = "found"
    NONE_FEASIBLE = "none_feasible"
    UNKNOWN = "unknown"


class ScoredConfig(_Out):
    """A ranked winner: the verdict, its score breakdown, and honest claim labels."""

    model_id: str
    quant: Quantization
    runtime: Runtime
    hardware_id: str
    context_tokens: int
    batch_size: int
    fit: FitResult
    score: float
    score_breakdown: dict[str, float]
    quality_label: ConfidenceLabel
    quality_reason: str
    benchmark_confidence: ConfidenceLabel
    evidence: EvidenceMatch
    #: Echoes the latency target as an *unverified* claim — never a measured number.
    latency_status: ReasonCode | None = None
    notes: str = ""


class RecommendationResult(_Out):
    """Top-3 winners + reasoned rejections + assumptions, ready for the reporter."""

    hardware_id: str
    status: RecommendationStatus
    top: list[ScoredConfig]
    rejected: list[RejectedConfig]
    assumptions: list[str]
