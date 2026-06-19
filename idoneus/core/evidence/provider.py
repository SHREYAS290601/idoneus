"""Injectable benchmark-evidence lookup — the Phase-4 seam.

The recommendation engine needs to know, for a candidate config + workload, whether
measured evidence exists and how closely it matches (Benchmark_Schema.md §3). That
store does not exist yet (Phase 4). Rather than hard-code "no evidence" inside the
engine, the engine depends on the ``EvidenceProvider`` *protocol* and is handed a
provider. This milestone ships only ``NullEvidenceProvider`` (always "none"), so every
config is honestly ``estimated`` today; Phase 4 supplies a SQLite-backed provider and
the same engine starts emitting ``measured`` / ``derived_from_similar_benchmark`` with
no signature change and no rewrite.

The grade -> confidence mapping is the honesty wall (Benchmark_Schema.md §3,
Data_Model.md §7): only an *exact* match earns ``measured``; a *near* match is
``derived_from_similar_benchmark`` (never upgraded to measured); *no* match is
``estimated`` (rules only). A validator pins that mapping so no provider can blur it.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, model_validator

from ..enums import ConfidenceLabel, Quantization, Runtime


class EvidenceGrade(StrEnum):
    """How closely a stored benchmark matches a candidate config + workload."""

    NONE = "none"
    NEAR = "near"
    EXACT = "exact"


#: The only honest grade -> confidence mapping (Benchmark_Schema.md §3). A near match
#: is *never* upgraded to measured; absence is estimated, not a guessed number.
GRADE_CONFIDENCE: dict[EvidenceGrade, ConfidenceLabel] = {
    EvidenceGrade.EXACT: ConfidenceLabel.MEASURED,
    EvidenceGrade.NEAR: ConfidenceLabel.DERIVED_FROM_SIMILAR_BENCHMARK,
    EvidenceGrade.NONE: ConfidenceLabel.ESTIMATED,
}


class EvidenceMatch(BaseModel):
    """Result of an evidence lookup for one candidate. Carries its own honest label."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    grade: EvidenceGrade
    confidence: ConfidenceLabel
    note: str = ""

    @model_validator(mode="after")
    def _grade_matches_confidence(self) -> EvidenceMatch:
        expected = GRADE_CONFIDENCE[self.grade]
        if self.confidence != expected:
            raise ValueError(
                f"grade {self.grade} must map to {expected}, not {self.confidence}"
            )
        return self


def none_match(note: str = "no benchmark store yet (Phase 4)") -> EvidenceMatch:
    """The honest 'no evidence' result: estimated, rules only."""
    return EvidenceMatch(
        grade=EvidenceGrade.NONE, confidence=ConfidenceLabel.ESTIMATED, note=note
    )


@runtime_checkable
class EvidenceProvider(Protocol):
    """Looks up measured evidence for a candidate config + workload.

    Implementations must never fabricate a row: a miss returns a ``NONE`` match
    (``estimated``), never a plausible number (Agents.md §3.4, Benchmark_Schema.md §6).
    """

    def lookup(
        self,
        model_id: str,
        quant: Quantization,
        runtime: Runtime,
        hardware_id: str,
        context_tokens: int,
        batch_size: int = 1,
    ) -> EvidenceMatch: ...


class NullEvidenceProvider:
    """The MVP provider: no benchmark store, so every lookup is honestly 'none'.

    Phase 4 replaces this with a SQLite-backed provider; the engine code is unchanged.
    """

    def lookup(
        self,
        model_id: str,
        quant: Quantization,
        runtime: Runtime,
        hardware_id: str,
        context_tokens: int,
        batch_size: int = 1,
    ) -> EvidenceMatch:
        return none_match()
