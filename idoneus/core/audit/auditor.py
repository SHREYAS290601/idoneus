"""The Auditor (Architecture.md §15, Agents.md §3.6) — deterministic, AI-free.

Every user-facing claim must be supported. The auditor checks each ``Claim`` against
three deterministic rules and reports the survivors, so the hard gates
(`unsupported_claim_rate = 0`, `report_factuality = 0`) are *provable*:

1. it carries a non-empty ``backing`` reference (a reason code / evidence note / rule);
2. it uses no forbidden phrasing (overclaiming superlatives / certainty);
3. a non-``measured`` claim that states a number-with-unit also hedges it (range /
   estimate marker) — a measured row is the only thing allowed an exact figure.

The auditor never *decides* anything and never invents text; an LLM may rephrase claims
upstream, but support is judged here by rules. This is exactly the gate that catches an
unlabeled "Q4 hurts coding" or a bare "runs under 10s" before it reaches the user.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from ..claims import Claim, Report
from ..enums import ConfidenceLabel
from . import constants as ac


class AuditFinding(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    claim: Claim
    ok: bool
    problems: list[str]


class AuditResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    findings: list[AuditFinding]

    @property
    def total(self) -> int:
        return len(self.findings)

    @property
    def unsupported(self) -> list[AuditFinding]:
        return [f for f in self.findings if not f.ok]

    @property
    def report_factuality(self) -> int:
        """Count of auditor-flagged statements (hard gate target: 0)."""
        return len(self.unsupported)

    @property
    def unsupported_claim_rate(self) -> float:
        """Flagged / total claims (hard gate target: 0)."""
        if not self.findings:
            return 0.0
        return self.report_factuality / self.total

    @property
    def clean(self) -> bool:
        return self.report_factuality == 0


def _problems(claim: Claim) -> list[str]:
    problems: list[str] = []
    if not claim.backing.strip():
        problems.append("missing backing")

    lower = claim.text.lower()
    for phrase in ac.FORBIDDEN_PHRASES:
        if phrase in lower:
            problems.append(f"forbidden phrasing: {phrase!r}")

    if claim.label is not ConfidenceLabel.MEASURED and ac.NUMBER_WITH_UNIT.search(claim.text):
        if not any(marker in lower for marker in ac.HEDGE_MARKERS):
            problems.append("unhedged numeric claim without a measured backing")

    return problems


def audit_claims(claims: list[Claim]) -> AuditResult:
    """Audit a flat list of claims."""
    findings = [
        AuditFinding(claim=c, ok=not (p := _problems(c)), problems=p) for c in claims
    ]
    return AuditResult(findings=findings)


def audit_report(report: Report) -> AuditResult:
    """Audit every claim in a report (the gate before user-facing output)."""
    return audit_claims(report.all_claims())
