"""Auditor: catches unsupported claims; clean reports meet the two hard gates (=0)."""

import pytest

from idoneus.core.audit.auditor import audit_claims, audit_report
from idoneus.core.claims import Claim
from idoneus.core.constraints.models import RecommendationConstraints
from idoneus.core.doctor.engine import diagnose
from idoneus.core.enums import ConfidenceLabel, Quantization, Runtime, Task
from idoneus.core.hardware.loader import load_hardware
from idoneus.core.metadata.loader import load_model
from idoneus.core.recommend.engine import recommend
from idoneus.core.report.render import build_report

HW = load_hardware("rtx_4090")


# --------------------------- unit-level rule checks --------------------------
def test_missing_backing_is_flagged():
    c = Claim(text="fits within VRAM", label=ConfidenceLabel.ESTIMATED, backing="")
    res = audit_claims([c])
    assert not res.clean
    assert "missing backing" in res.unsupported[0].problems


def test_forbidden_phrasing_is_flagged():
    c = Claim(text="this is the best model, definitely",
              label=ConfidenceLabel.ESTIMATED, backing="rule:x")
    res = audit_claims([c])
    assert not res.clean
    assert any("forbidden" in p for p in res.unsupported[0].problems)


def test_unhedged_number_is_flagged():
    c = Claim(text="uses 20 GiB", label=ConfidenceLabel.ESTIMATED, backing="rule:mem")
    assert not audit_claims([c]).clean


def test_hedged_number_passes():
    c = Claim(text="estimated 18.2–22.3 GiB", label=ConfidenceLabel.ESTIMATED,
              backing="rule:mem")
    assert audit_claims([c]).clean


def test_measured_number_may_be_exact():
    # A measured row is the only thing allowed an exact figure.
    c = Claim(text="20.3 GiB peak", label=ConfidenceLabel.MEASURED, backing="bench:1")
    assert audit_claims([c]).clean


def test_rate_and_factuality_computed():
    good = Claim(text="estimated range 1–2 GiB", label=ConfidenceLabel.ESTIMATED,
                 backing="rule:m")
    bad = Claim(text="20 GiB", label=ConfidenceLabel.ESTIMATED, backing="rule:m")
    res = audit_claims([good, bad])
    assert res.report_factuality == 1
    assert res.unsupported_claim_rate == 0.5


# ------------------------------ the hard gates -------------------------------
def _scenarios():
    base = [
        RecommendationConstraints(task=Task.CODING, context_tokens=16384),
        RecommendationConstraints(task=Task.CODING, context_tokens=16384,
                                  latency_target_s=10.0),
        RecommendationConstraints(task=Task.CHAT, context_tokens=4096,
                                  model_family="qwen"),
        RecommendationConstraints(task=Task.CODING, context_tokens=40000,
                                  model_family="qwen"),  # none feasible
    ]
    return [recommend(c, HW) for c in base]


@pytest.mark.parametrize("result", _scenarios())
def test_generated_reports_meet_both_hard_gates(result):
    audit = audit_report(build_report(result))
    assert audit.report_factuality == 0
    assert audit.unsupported_claim_rate == 0.0


def test_report_with_doctor_section_is_clean():
    result = recommend(RecommendationConstraints(task=Task.CODING, context_tokens=32768),
                       load_hardware("rtx_3060"))
    doc = diagnose(load_model("qwen2.5-coder-14b"), Quantization.GGUF_Q4,
                   Runtime.OLLAMA, load_hardware("rtx_3060"), 32768)
    audit = audit_report(build_report(result, doctor=doc))
    assert audit.clean
