"""Output formatting for the CLI (CLI_Design.md §1, §4).

Same data, multiple renderings: deterministic human text by default, ``--json`` for
machines, ``--format md|json|yaml`` for documents. Honesty rules are upheld upstream
(labeled, hedged claims from the report layer); these helpers only serialize. No logic.
"""

from __future__ import annotations

import json

import yaml
from pydantic import BaseModel

from ..core.doctor.results import DoctorResult, RiskStatus
from ..core.recommend.results import RecommendationResult
from ..core.report.explain import claims_for_scored
from ..core.schemas import HardwareProfile

_RISK_GLYPH = {RiskStatus.PASS: "\u2713", RiskStatus.WARN: "\u26a0", RiskStatus.FAIL: "\u2717"}


def to_json(model: BaseModel) -> str:
    return json.dumps(model.model_dump(mode="json"), indent=2)


def to_yaml(model: BaseModel) -> str:
    return yaml.safe_dump(model.model_dump(mode="json"), sort_keys=False).rstrip() + "\n"


def dump_structured(model: BaseModel, fmt: str) -> str:
    """Serialize a pydantic model as ``json`` or ``yaml`` (for --json / --format)."""
    if fmt == "json":
        return to_json(model)
    if fmt == "yaml":
        return to_yaml(model)
    raise ValueError(f"unsupported structured format: {fmt!r}")


def format_profile(hw: HardwareProfile) -> str:
    if hw.is_unified_memory:
        parts = [hw.name, f"{hw.memory_capacity_gib:.0f} GB unified memory"]
    else:
        parts = [hw.name, f"{hw.memory_capacity_gib:.0f} GB VRAM"]
    if hw.ram_gb is not None:
        parts.append(f"{hw.ram_gb:.0f} GB RAM")
    if hw.memory_bandwidth_gbps is not None:
        parts.append(f"{hw.memory_bandwidth_gbps:.0f} GB/s")
    accelerators = []
    if hw.fp8:
        accelerators.append("FP8")
    if hw.fp4:
        accelerators.append("FP4")
    if accelerators:
        parts.append("+".join(accelerators))
    if hw.engine_maturity != "full":
        parts.append(f"engine={hw.engine_maturity}")
    parts.append("CUDA" if hw.cuda else "no CUDA")
    parts.append(hw.hardware_class)
    parts.append(f"source={hw.source.value}")
    return " · ".join(parts)


def _memory_label_from_notes(notes: str) -> str:
    return "Unified memory" if "unified memory" in notes else "VRAM"


def format_recommendation(
    result: RecommendationResult, *, neutral: bool = False, explain: bool = False
) -> str:
    """Compact, honest terminal rendering: ranges + inline labels + verdict (CLI §3)."""
    lines = [f"# Idoneus recommendation — {result.hardware_id}", ""]

    for i, s in enumerate(result.top, start=1):
        est = s.fit.estimate
        kind = "calibrated" if est and est.calibration_factor is not None else "estimated"
        memory_label = _memory_label_from_notes(s.fit.notes)
        lines.append(f"#{i}  {s.model_id} · {s.quant.value} · {s.runtime.value}")
        if est is not None:
            lines.append(
                f"    {memory_label:<14} {est.low_gib:.1f}\u2013{est.high_gib:.1f} GiB  "
                f"({kind})   fit: {s.fit.status.value}"
            )
        lines.append(f"    confidence: {s.benchmark_confidence.value}")
        if explain:
            for claim in claims_for_scored(s):
                lines.append(f"      - {claim.text}  [{claim.label.value}]")
        if i == 1 and not neutral:
            lines.append("    Verdict: run this; verify with `idoneus benchmark`")
        lines.append("")

    if not result.top:
        lines.append("No feasible configuration under these constraints.")
        lines.append("")

    if result.rejected:
        lines.append("Rejected")
        for r in result.rejected:
            reasons = ", ".join(c.value for c in r.reason_codes)
            lines.append(f"  {r.model_id} · {r.quant.value} · {r.runtime.value}  — {reasons}")
        lines.append("")

    if result.assumptions:
        lines.append("Assumptions")
        for a in result.assumptions:
            lines.append(f"  - {a}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def format_compare(rows: list[dict]) -> str:
    """Aligned side-by-side of candidate configs (fit, range, confidence, measured?)."""
    header = f"{'config':<44} {'fit':<13} {'Memory GiB':<16} {'confidence':<28} measured"
    lines = [header, "-" * len(header)]
    for r in rows:
        rng = r["range"] or "unknown"
        lines.append(
            f"{r['config']:<44} {r['fit']:<13} {rng:<16} {r['confidence']:<28} "
            f"{'yes' if r['measured'] else 'no'}"
        )
    return "\n".join(lines) + "\n"


def format_doctor(result: DoctorResult) -> str:
    """Per-risk pass/warn/fail with glyphs, reasons, and fixes (CLI §3)."""
    lines = []
    for f in result.findings:
        glyph = _RISK_GLYPH[f.status]
        lines.append(f"{glyph} {f.name.value}: {f.reason}")
        if f.fix:
            lines.append(f"    fix: {f.fix}")
    verdict = "blocking risk found" if result.blocking else "no blocking risks"
    lines.append(f"=> {verdict}")
    return "\n".join(lines) + "\n"
