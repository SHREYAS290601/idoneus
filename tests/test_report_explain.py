"""Explainer: rule outputs -> labeled, backed Claims (hedged numbers, honest labels)."""

from idoneus.core.constraints.models import RecommendationConstraints
from idoneus.core.doctor.engine import diagnose
from idoneus.core.enums import ConfidenceLabel, Quantization, Runtime, Task
from idoneus.core.feasibility.engine import evaluate
from idoneus.core.hardware.loader import load_hardware
from idoneus.core.metadata.loader import load_model
from idoneus.core.recommend.engine import recommend
from idoneus.core.report.explain import (
    claim_for_rejection,
    claims_for_doctor,
    claims_for_fit,
    claims_for_scored,
)

HW = load_hardware("rtx_4090")


def test_every_claim_has_label_and_backing():
    fit = evaluate(load_model("qwen2.5-coder-14b"), Quantization.AWQ_4BIT,
                   Runtime.VLLM, HW, 16384)
    for claim in claims_for_fit(fit):
        assert claim.label in set(ConfidenceLabel)
        assert claim.backing  # non-empty backing reference


def test_memory_claim_is_a_hedged_range_not_a_bare_number():
    fit = evaluate(load_model("qwen2.5-coder-14b"), Quantization.AWQ_4BIT,
                   Runtime.VLLM, HW, 16384)
    mem = next(c for c in claims_for_fit(fit) if "GiB" in c.text)
    assert "–" in mem.text  # an explicit range
    assert "estimated" in mem.text or "calibrated" in mem.text


def test_apple_memory_claim_uses_unified_memory_not_vram():
    fit = evaluate(
        load_model("qwen2.5-coder-14b"),
        Quantization.GGUF_Q4,
        Runtime.OLLAMA,
        load_hardware("m3_max_36gb"),
        16384,
    )
    texts = [c.text for c in claims_for_fit(fit)]
    assert any("unified memory" in text for text in texts)
    assert all("VRAM" not in text for text in texts)


def test_scored_quality_claim_keeps_heuristic_label():
    res = recommend(RecommendationConstraints(task=Task.CODING, context_tokens=16384), HW)
    claims = claims_for_scored(res.top[0])
    quality = next(c for c in claims if c.backing == "heuristic:task_quality")
    assert quality.label is ConfidenceLabel.DERIVED_FROM_GENERAL_OBSERVATION


def test_scored_latency_claim_is_hedged_and_estimated():
    res = recommend(
        RecommendationConstraints(task=Task.CODING, context_tokens=16384,
                                  latency_target_s=10.0),
        HW,
    )
    claims = claims_for_scored(res.top[0])
    latency = next(c for c in claims if c.backing == "latency_target_unverified")
    assert latency.label is ConfidenceLabel.ESTIMATED
    assert "estimated" in latency.text and "verify" in latency.text


def test_rejection_claim_carries_a_reason():
    res = recommend(
        RecommendationConstraints(task=Task.CODING, context_tokens=40000,
                                  model_family="qwen"),
        HW,
    )
    rej = res.rejected[0]
    claim = claim_for_rejection(rej)
    assert claim.text
    assert claim.backing == rej.reason_codes[0].value


def test_doctor_claims_include_status_and_fix():
    result = diagnose(load_model("qwen2.5-coder-14b"), Quantization.GGUF_Q4,
                      Runtime.OLLAMA, load_hardware("rtx_3060"), 32768)
    claims = claims_for_doctor(result)
    assert len(claims) == 5
    # A failing/ warning risk surfaces its fix in the text.
    assert any("fix:" in c.text for c in claims)
    for c in claims:
        assert c.backing.startswith("doctor:")
        assert c.label is ConfidenceLabel.ESTIMATED
