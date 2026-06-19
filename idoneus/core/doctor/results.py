"""Output shapes for `doctor` (Rule_Engine.md §6, CLI_Design.md §3).

Operational risk is **distinct from fit**: a config can fit yet still carry a quiet
failure (OOM at long context under concurrency, silent RAM offload, a mismatched
runtime path). Each check returns a ``RiskFinding`` with ``pass|warn|fail``, a reason,
and a concrete fix. A ``fail`` is a blocking risk (CLI exit 2, wired in Phase 6).
Findings are deterministic engine outputs labeled ``estimated`` — never a measured
speed claim.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from ..enums import ConfidenceLabel


class RiskName(StrEnum):
    LOAD = "load"
    CONTEXT_OOM = "context_oom"
    CONCURRENCY = "concurrency"
    OFFLOAD = "offload"
    RUNTIME_MISMATCH = "runtime_mismatch"


class RiskStatus(StrEnum):
    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"


#: Severity order for computing the overall status (worst wins).
_SEVERITY: dict[RiskStatus, int] = {
    RiskStatus.PASS: 0,
    RiskStatus.WARN: 1,
    RiskStatus.FAIL: 2,
}


class RiskFinding(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: RiskName
    status: RiskStatus
    reason: str
    fix: str = ""
    confidence: ConfidenceLabel = ConfidenceLabel.ESTIMATED


class DoctorResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    findings: list[RiskFinding]

    @property
    def overall(self) -> RiskStatus:
        return max(
            (f.status for f in self.findings),
            key=lambda s: _SEVERITY[s],
            default=RiskStatus.PASS,
        )

    @property
    def blocking(self) -> bool:
        """True if any risk is a hard fail (maps to CLI exit 2 later)."""
        return any(f.status is RiskStatus.FAIL for f in self.findings)
