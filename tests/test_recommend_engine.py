"""Recommendation engine: ranking, evidence wiring, honest latency, rejections."""

from unittest.mock import patch

from idoneus.core.constraints.models import RecommendationConstraints
from idoneus.core.enums import (
    ConfidenceLabel,
    FitStatus,
    Quantization,
    ReasonCode,
    Runtime,
    Task,
)
from idoneus.core.evidence.provider import EvidenceGrade, EvidenceMatch, none_match
from idoneus.core.hardware.loader import load_hardware
from idoneus.core.metadata.loader import load_model
from idoneus.core.recommend.engine import recommend
from idoneus.core.recommend.results import Candidate, CandidatePool, RecommendationStatus
from idoneus.core.schemas import FitResult

HW = load_hardware("rtx_4090")


def _constraints(**kw):
    base = dict(task=Task.CODING, context_tokens=16384)
    base.update(kw)
    return RecommendationConstraints(**base)


class StubExactProvider:
    """Returns an exact (measured) match for one target config, none otherwise."""

    def __init__(self, model_id, quant, runtime):
        self.target = (model_id, quant, runtime)

    def lookup(self, model_id, quant, runtime, hardware_id, context_tokens, batch_size=1):
        if (model_id, quant, runtime) == self.target:
            return EvidenceMatch(
                grade=EvidenceGrade.EXACT, confidence=ConfidenceLabel.MEASURED
            )
        return none_match()


class StubNearProvider:
    def lookup(self, model_id, quant, runtime, hardware_id, context_tokens, batch_size=1):
        return EvidenceMatch(
            grade=EvidenceGrade.NEAR,
            confidence=ConfidenceLabel.DERIVED_FROM_SIMILAR_BENCHMARK,
            note="measured on RTX 3090, you have RTX 4090",
        )


def test_recommend_returns_top3_and_rejections():
    res = recommend(_constraints(), HW)
    assert res.status is RecommendationStatus.FOUND
    assert 1 <= len(res.top) <= 3
    assert res.rejected  # FP16 large models etc. are rejected with reasons
    # Ranking is by descending score.
    scores = [s.score for s in res.top]
    assert scores == sorted(scores, reverse=True)


def test_every_rejected_config_has_a_reason():
    res = recommend(_constraints(context_tokens=32768), HW)
    for rej in res.rejected:
        assert rej.reason_codes


def test_measured_config_ranks_higher_than_unmeasured():
    # Baseline: no evidence anywhere -> all 'estimated'.
    base = recommend(_constraints(), HW)
    target = base.top[-1]  # take a lower-ranked feasible config
    base_score = target.score

    provider = StubExactProvider(target.model_id, target.quant, target.runtime)
    boosted = recommend(_constraints(), HW, evidence_provider=provider)

    same = next(
        s
        for s in boosted.top
        if (s.model_id, s.quant, s.runtime)
        == (target.model_id, target.quant, target.runtime)
    )
    # The measured row raises both its confidence label and its score (Eval §3).
    assert same.benchmark_confidence is ConfidenceLabel.MEASURED
    assert same.score > base_score
    # And it now ranks first among the winners.
    assert boosted.top[0].benchmark_confidence is ConfidenceLabel.MEASURED


def test_near_match_labeled_derived_never_measured():
    res = recommend(_constraints(), HW, evidence_provider=StubNearProvider())
    assert res.top
    for s in res.top:
        assert s.benchmark_confidence is ConfidenceLabel.DERIVED_FROM_SIMILAR_BENCHMARK
        assert s.evidence.confidence is not ConfidenceLabel.MEASURED


def test_no_exact_latency_claim_without_a_measured_row():
    res = recommend(_constraints(latency_target_s=10.0), HW)
    for s in res.top:
        # The target is echoed as unverified; there is no latency number on the config.
        assert s.latency_status is ReasonCode.LATENCY_TARGET_UNVERIFIED
        assert not hasattr(s, "latency_ms")
    assert any("unverified" in a for a in res.assumptions)


def test_default_run_is_all_estimated_and_flags_it():
    res = recommend(_constraints(), HW)
    assert all(s.benchmark_confidence is ConfidenceLabel.ESTIMATED for s in res.top)
    assert any("estimated" in a for a in res.assumptions)


def test_none_feasible_when_context_exceeds_all_models():
    # qwen models in the wedge max out below 200k; this leaves nothing feasible.
    res = recommend(_constraints(model_family="qwen", context_tokens=200000), HW)
    assert res.status is RecommendationStatus.NONE_FEASIBLE
    assert res.top == []
    assert res.rejected
    assert all(
        ReasonCode.CONTEXT_EXCEEDS_MODEL_MAX in r.reason_codes for r in res.rejected
    )


def test_unknown_when_every_rejection_is_unknown_metadata():
    # Evaluation §3: unknown metadata → unknown verdict, not a guess.
    model = load_model("qwen2.5-coder-14b")
    unknown_fit = FitResult(
        status=FitStatus.UNKNOWN,
        reason_codes=[ReasonCode.UNKNOWN_MODEL_METADATA],
        available_gib=HW.vram_gb,
        confidence=ConfidenceLabel.UNKNOWN,
    )
    rejected = [
        Candidate(
            model=model,
            quant=Quantization.AWQ_4BIT,
            runtime=Runtime.VLLM,
            hardware_id=HW.hardware_id,
            context_tokens=16384,
            batch_size=1,
            fit=unknown_fit,
        ),
    ]
    pool = CandidatePool(feasible=[], rejected=rejected)
    with patch("idoneus.core.recommend.engine.generate_candidates", return_value=pool):
        res = recommend(_constraints(), HW)
    assert res.status is RecommendationStatus.UNKNOWN
    assert res.top == []
    assert all(r.status is FitStatus.UNKNOWN for r in res.rejected)
    assert all(ReasonCode.UNKNOWN_MODEL_METADATA in r.reason_codes for r in res.rejected)


def test_calibration_sharpens_recommend_estimates_and_is_noted():
    from idoneus.core.schemas import Calibration

    cal = Calibration(hardware_id="rtx_4090", correction_factor=1.12, n_samples=3,
                      learned_at="2026-06-19T12:00:00Z")
    raw = recommend(_constraints(), HW)
    calibrated = recommend(_constraints(), HW, calibration=cal)

    def _point(result, key):
        s = next(x for x in result.top
                 if (x.model_id, x.quant, x.runtime) == key)
        return s.fit.estimate.point_gib

    top_key = (raw.top[0].model_id, raw.top[0].quant, raw.top[0].runtime)
    # Same config's estimate is scaled by the learned factor.
    assert abs(_point(calibrated, top_key) - _point(raw, top_key) * 1.12) < 1e-6
    # The calibrated estimate records the factor, but the label stays estimated.
    cal_top = next(x for x in calibrated.top
                   if (x.model_id, x.quant, x.runtime) == top_key)
    assert cal_top.fit.estimate.calibration_factor == 1.12
    assert cal_top.benchmark_confidence is ConfidenceLabel.ESTIMATED
    assert any("calibrated" in a for a in calibrated.assumptions)


def test_coding_prefers_q5_over_q4_in_ranking_all_else_equal():
    # Within one model, the labeled heuristic ranks Q5 above aggressive Q4 for coding.
    # top_n is raised so both quants of the model are present (non-vacuous assertion).
    res = recommend(_constraints(model_family="deepseek"), HW, top_n=50)
    by_key = {(s.model_id, s.quant): s.score for s in res.top}
    mid = "deepseek-r1-distill-qwen-14b"
    assert (mid, Quantization.GGUF_Q5) in by_key
    assert (mid, Quantization.GGUF_Q4) in by_key
    assert by_key[(mid, Quantization.GGUF_Q5)] > by_key[(mid, Quantization.GGUF_Q4)]
