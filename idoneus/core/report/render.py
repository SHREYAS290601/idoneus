"""Recommendation Reporter (Agents.md §3.5): structured results -> Report -> Markdown.

Composition only — it assembles already-labeled ``Claim``s into a ``Report`` and renders
deterministic Markdown. "Hedge the estimate, commit to the verdict": the verdict line is
decisive while every number stays a labeled, hedged claim. Labels are rendered inline so
they are always visible (CLI_Design.md §4).

AI is optional and confined to *paraphrasing* claim text (``paraphrase_report``); it
never changes a label or backing, and the auditor runs over the result regardless. With
the default ``NullLLMClient`` (empty completion) paraphrasing is a no-op, so the offline
path is pure templating.
"""

from __future__ import annotations

from ..ai.client import LLMClient
from ..claims import Claim, Report, ReportSection
from ..doctor.results import DoctorResult
from ..enums import ConfidenceLabel, ReasonCode
from ..recommend.results import RecommendationResult, RecommendationStatus
from .explain import claim_for_rejection, claims_for_doctor, claims_for_scored

#: Backings whose claims carry a *decision* (the fit verdict, the recommendation verdict,
#: or a rejection reason). The AI paraphrase must never touch these — softening a
#: `does_not_fit` or the verdict is the exact anti-pattern Agents.md §2/§6 forbids.
_PROTECTED_BACKING_PREFIXES = ("rule:fit", "rule:verdict")
_REASON_BACKINGS = frozenset(code.value for code in ReasonCode)

_VERDICT = {
    RecommendationStatus.FOUND: "Verdict: run #1; verify with `idoneus benchmark`",
    RecommendationStatus.NONE_FEASIBLE: (
        "Verdict: no configuration fits these constraints — reduce context or model size"
    ),
    RecommendationStatus.UNKNOWN: (
        "Verdict: cannot decide — metadata is missing for these configs"
    ),
}


def build_report(
    result: RecommendationResult,
    doctor: DoctorResult | None = None,
) -> Report:
    """Assemble a ranked recommendation (and optional doctor run) into a Report."""
    sections: list[ReportSection] = []

    for i, scored in enumerate(result.top, start=1):
        heading = f"#{i}  {scored.model_id} · {scored.quant.value} · {scored.runtime.value}"
        claims = claims_for_scored(scored)
        if i == 1:
            claims.append(
                Claim(
                    text=_VERDICT[result.status],
                    label=ConfidenceLabel.ESTIMATED,
                    backing="rule:verdict",
                )
            )
        sections.append(ReportSection(heading=heading, claims=claims))

    if not result.top:
        sections.append(
            ReportSection(
                heading="No feasible configuration",
                claims=[
                    Claim(
                        text=_VERDICT[result.status],
                        label=ConfidenceLabel.ESTIMATED,
                        backing="rule:verdict",
                    )
                ],
            )
        )

    if result.rejected:
        sections.append(
            ReportSection(
                heading="Rejected",
                claims=[claim_for_rejection(r) for r in result.rejected],
            )
        )

    if doctor is not None:
        sections.append(
            ReportSection(heading="Operational risks", claims=claims_for_doctor(doctor))
        )

    if result.assumptions:
        sections.append(
            ReportSection(
                heading="Assumptions",
                claims=[
                    Claim(text=a, label=ConfidenceLabel.ESTIMATED, backing="rule:assumption")
                    for a in result.assumptions
                ],
            )
        )

    return Report(title=f"Idoneus recommendation — {result.hardware_id}", sections=sections)


def to_markdown(report: Report) -> str:
    """Render a Report to deterministic Markdown with inline confidence labels."""
    lines = [f"# {report.title}", ""]
    for section in report.sections:
        lines.append(f"## {section.heading}")
        for claim in section.claims:
            lines.append(f"- {claim.text}  `[{claim.label.value}]`")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def paraphrase_report(report: Report, llm: LLMClient) -> Report:
    """Optionally rephrase each claim's text via the LLM, preserving label + backing.

    An empty completion (the NullLLMClient default) leaves the claim unchanged, so the
    offline path is pure templating. The caller must still audit the result.
    """
    sections = [
        ReportSection(
            heading=s.heading,
            claims=[_paraphrase_claim(c, llm) for c in s.claims],
        )
        for s in report.sections
    ]
    return Report(title=report.title, sections=sections)


def _is_decision_bearing(claim: Claim) -> bool:
    return (
        claim.backing.startswith(_PROTECTED_BACKING_PREFIXES)
        or claim.backing in _REASON_BACKINGS
    )


def _paraphrase_claim(claim: Claim, llm: LLMClient) -> Claim:
    # Never let AI rephrase a verdict / fit decision / rejection reason (Agents.md §2).
    if _is_decision_bearing(claim):
        return claim
    rewritten = llm.complete(
        prompt=claim.text,
        system="Rephrase this claim in plain language. Do not add or change any number.",
    ).strip()
    if not rewritten:
        return claim
    return Claim(text=rewritten, label=claim.label, backing=claim.backing)
