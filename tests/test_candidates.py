"""Candidate generation: routing, family filtering, and reasoned rejections."""

from idoneus.core.constraints.models import RecommendationConstraints
from idoneus.core.enums import FitStatus, Quantization, Runtime, Task
from idoneus.core.hardware.loader import load_hardware
from idoneus.core.recommend.candidates import generate_candidates


def _pool(family=None, context=16384, batch=1):
    c = RecommendationConstraints(
        task=Task.CODING,
        context_tokens=context,
        model_family=family,
        batch_size=batch,
    )
    return generate_candidates(c, load_hardware("rtx_4090"))


def test_generates_feasible_candidates_on_4090():
    pool = _pool()
    assert pool.feasible, "expected some feasible configs on a 24 GiB 4090"
    # All feasible are fits/borderline.
    assert all(
        cand.fit.status in (FitStatus.FITS, FitStatus.BORDERLINE)
        for cand in pool.feasible
    )


def test_every_rejected_carries_a_reason_code():
    pool = _pool(context=32768)
    assert pool.rejected
    for cand in pool.rejected:
        assert cand.fit.reason_codes, (cand.model.model_id, cand.quant, cand.runtime)


def test_routing_gguf_to_llama_cpp_ollama_only():
    # No GGUF candidate is ever generated against vLLM (routing via authored rules).
    pool = _pool()
    for cand in pool.feasible + pool.rejected:
        if cand.quant in (Quantization.GGUF_Q4, Quantization.GGUF_Q5):
            assert cand.runtime in (Runtime.LLAMA_CPP, Runtime.OLLAMA)
        if cand.quant in (Quantization.AWQ_4BIT, Quantization.GPTQ_4BIT):
            assert cand.runtime is Runtime.VLLM


def test_family_filter_restricts_models():
    qwen = _pool(family="qwen")
    assert qwen.feasible or qwen.rejected
    seen = {c.model.family for c in qwen.feasible + qwen.rejected}
    assert seen == {"qwen"}


def test_fp16_32b_rejected_for_weights_on_4090():
    pool = _pool(family="qwen")
    fp16_32b = [
        c
        for c in pool.rejected
        if c.model.model_id == "qwen2.5-coder-32b" and c.quant is Quantization.FP16
    ]
    assert fp16_32b
    assert fp16_32b[0].fit.status is FitStatus.DOES_NOT_FIT


def test_no_routed_candidate_is_runtime_incompatible():
    # Because we only enumerate routed pairs, rejections are real feasibility/hardware
    # failures, not RUNTIME_NOT_COMPATIBLE noise.
    from idoneus.core.enums import ReasonCode

    pool = _pool()
    for cand in pool.rejected:
        assert ReasonCode.RUNTIME_NOT_COMPATIBLE not in cand.fit.reason_codes
