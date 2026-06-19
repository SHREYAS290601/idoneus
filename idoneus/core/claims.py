"""The claim contract — the unit the auditor polices (Architecture.md §15, Agents.md §5).

Every user-facing statement Idoneus emits is a ``Claim``: a piece of text, the single
``ConfidenceLabel`` it resolves to, and a ``backing`` reference (a reason code, an
evidence note, or ``rule:<name>``) that says *why* it is supported. "A claim with no
label is a bug" (CLAUDE.md #3); this type makes the label non-optional, and the auditor
additionally requires a non-empty backing. Lives in a neutral module so both the report
and audit layers depend on it without coupling to each other.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from .enums import ConfidenceLabel


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str
    label: ConfidenceLabel
    backing: str


class ReportSection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    heading: str
    claims: list[Claim]


class Report(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    title: str
    sections: list[ReportSection]

    def all_claims(self) -> list[Claim]:
        return [claim for section in self.sections for claim in section.claims]
