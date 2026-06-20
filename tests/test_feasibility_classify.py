"""End-to-end feasibility verdicts — the deterministic Evaluation.md §3 cases."""

import pytest

from idoneus.core.enums import (
    DataSource,
    FitStatus,
    QualityTier,
    Quantization,
    ReasonCode,
    Runtime,
)
from idoneus.core.feasibility.engine import evaluate, evaluate_config
from idoneus.core.hardware.loader import load_hardware
from idoneus.core.metadata.loader import load_model
from idoneus.core.schemas import ModelMetadata


def test_fp16_over_vram_rejected_with_weights_reason():
    # 32B FP16 ~= 59.6 GiB of weights, far over a 24 GiB 4090.
    res = evaluate_config(
        "qwen2.5-coder-32b", Quantization.FP16, Runtime.VLLM, "rtx_4090", 4096
    )
    assert res.status is FitStatus.DOES_NOT_FIT
    assert ReasonCode.MODEL_WEIGHTS_EXCEED_VRAM in res.reason_codes


def test_awq_14b_fits_on_4090():
    res = evaluate_config(
        "qwen2.5-coder-14b", Quantization.AWQ_4BIT, Runtime.VLLM, "rtx_4090", 16384
    )
    assert res.status is FitStatus.FITS
    assert res.reason_codes == []
    assert res.estimate is not None


def test_context_flip_4k_fits_32k_does_not():
    # 14B GGUF-Q4 on llama.cpp on a 12 GiB 3060: fits at 4k, KV pushes it over at 32k.
    fit_4k = evaluate_config(
        "qwen2.5-coder-14b", Quantization.GGUF_Q4, Runtime.LLAMA_CPP, "rtx_3060", 4096
    )
    fit_32k = evaluate_config(
        "qwen2.5-coder-14b", Quantization.GGUF_Q4, Runtime.LLAMA_CPP, "rtx_3060", 32768
    )
    assert fit_4k.status is FitStatus.FITS
    assert fit_32k.status is FitStatus.DOES_NOT_FIT
    assert ReasonCode.KV_CACHE_EXCEEDS_REMAINING_MEMORY in fit_32k.reason_codes
    # the flip is driven by KV growth
    assert fit_32k.estimate.kv_cache_gib > fit_4k.estimate.kv_cache_gib


def test_unknown_metadata_yields_unknown_reason():
    res = evaluate_config(
        "mixtral-8x7b", Quantization.AWQ_4BIT, Runtime.VLLM, "rtx_4090", 4096
    )
    assert res.status is FitStatus.UNKNOWN
    assert res.reason_codes == [ReasonCode.UNKNOWN_MODEL_METADATA]
    assert res.confidence.value == "unknown"


def test_gguf_on_vllm_rejected_as_incompatible():
    res = evaluate_config(
        "qwen2.5-coder-14b", Quantization.GGUF_Q4, Runtime.VLLM, "rtx_4090", 4096
    )
    assert res.status is FitStatus.DOES_NOT_FIT
    assert ReasonCode.RUNTIME_NOT_COMPATIBLE in res.reason_codes


def test_vllm_on_apple_rejected_without_cuda():
    res = evaluate_config(
        "qwen2.5-coder-14b", Quantization.AWQ_4BIT, Runtime.VLLM, "m3_max_36gb", 4096
    )
    assert res.status is FitStatus.DOES_NOT_FIT
    assert ReasonCode.GPU_REQUIRED_ABSENT in res.reason_codes


def test_cuda_runtime_on_amd_profile_rejected_without_guessing_rocm():
    res = evaluate_config(
        "mistral-7b-instruct-v0.3",
        Quantization.AWQ_4BIT,
        Runtime.VLLM,
        "rx_7900_xtx",
        4096,
    )
    assert res.status is FitStatus.DOES_NOT_FIT
    assert ReasonCode.GPU_REQUIRED_ABSENT in res.reason_codes

    gguf = evaluate_config(
        "mistral-7b-instruct-v0.3",
        Quantization.GGUF_Q4,
        Runtime.OLLAMA,
        "rx_7900_xtx",
        4096,
    )
    assert gguf.status in (FitStatus.FITS, FitStatus.BORDERLINE)


def test_pascal_profile_rejects_vllm_but_allows_gguf_path():
    vllm = evaluate_config(
        "qwen2.5-coder-7b",
        Quantization.AWQ_4BIT,
        Runtime.VLLM,
        "gtx_1080_ti",
        4096,
    )
    assert vllm.status is FitStatus.DOES_NOT_FIT
    assert ReasonCode.RUNTIME_NOT_COMPATIBLE in vllm.reason_codes

    gguf = evaluate_config(
        "qwen2.5-coder-7b",
        Quantization.GGUF_Q4,
        Runtime.LLAMA_CPP,
        "gtx_1080_ti",
        4096,
    )
    assert gguf.status in (FitStatus.FITS, FitStatus.BORDERLINE)


@pytest.mark.parametrize(
    ("model_id", "family"),
    [
        ("qwen2.5-coder-1.5b", "qwen"),
        ("mistral-nemo-instruct-2407", "mistral"),
        ("glm-4-9b-chat", "glm"),
    ],
)
def test_added_open_models_route_to_quantized_gguf(model_id, family):
    model = load_model(model_id)
    assert model.family == family
    res = evaluate_config(model_id, Quantization.GGUF_Q4, Runtime.OLLAMA, "rtx_4090", 4096)
    assert res.status is FitStatus.FITS


def test_apple_unified_memory_overflow_uses_unified_reason():
    res = evaluate_config(
        "qwen2.5-coder-32b", Quantization.GGUF_Q5, Runtime.OLLAMA, "m2_pro_16gb", 32768
    )
    assert res.status in (FitStatus.BORDERLINE, FitStatus.DOES_NOT_FIT)
    assert any(
        code
        in {
            ReasonCode.MODEL_FOOTPRINT_EXCEEDS_UNIFIED_MEMORY,
            ReasonCode.KV_CACHE_EXCEEDS_UNIFIED_MEMORY,
        }
        for code in res.reason_codes
    )
    assert ReasonCode.MODEL_WEIGHTS_EXCEED_VRAM not in res.reason_codes
    assert "unified memory estimate" in res.notes


def test_every_non_fit_has_a_reason_code():
    model = load_model("qwen2.5-coder-32b")
    hw = load_hardware("rtx_3060")
    # sweep contexts and quants; any non-fit must carry >= 1 reason code.
    for quant in (Quantization.FP16, Quantization.AWQ_4BIT, Quantization.GGUF_Q4):
        runtime = Runtime.VLLM if quant != Quantization.GGUF_Q4 else Runtime.LLAMA_CPP
        for ctx in (4096, 16384, 32768):
            res = evaluate(model, quant, runtime, hw, ctx)
            if res.status is not FitStatus.FITS:
                assert res.reason_codes, (quant, ctx)


def test_borderline_when_band_straddles_limit():
    # Construct a case tuned to straddle: 14B AWQ on a 12 GiB 3060 at 4k.
    res = evaluate_config(
        "qwen2.5-coder-14b", Quantization.AWQ_4BIT, Runtime.VLLM, "rtx_3060", 4096
    )
    assert res.status is FitStatus.BORDERLINE
    assert res.reason_codes  # borderline still carries a reason


def test_non_positive_workload_rejected():
    # A zero/negative workload is a usage error, not a free-fitting config.
    with pytest.raises(ValueError):
        evaluate_config("qwen2.5-coder-7b", Quantization.FP16, Runtime.VLLM, "rtx_4090", 0)
    with pytest.raises(ValueError):
        evaluate_config(
            "qwen2.5-coder-7b", Quantization.FP16, Runtime.VLLM, "rtx_4090", 4096,
            batch_size=0,
        )


def test_context_over_model_max_is_flagged_distinctly():
    # 7B model max is 32768; a 131072 request is impossible regardless of VRAM.
    res = evaluate_config(
        "qwen2.5-coder-7b", Quantization.AWQ_4BIT, Runtime.VLLM, "rtx_4090", 131072
    )
    assert res.status is FitStatus.DOES_NOT_FIT
    assert res.reason_codes == [ReasonCode.CONTEXT_EXCEEDS_MODEL_MAX]
    # ...and is NOT misreported as a memory failure.
    assert ReasonCode.KV_CACHE_EXCEEDS_REMAINING_MEMORY not in res.reason_codes


def test_overflow_reason_blames_footprint_not_kv_when_kv_negligible():
    # Weights (~23.8 GiB) fit under 24 GiB alone, but weights+overhead+buffer overrun
    # at a tiny 128-token context where KV is negligible. KV must not take the blame.
    big = ModelMetadata(
        model_id="synthetic-12-8b", family="qwen", params_billion=12.8, layers=48,
        hidden_size=5120, num_attention_heads=40, num_key_value_heads=8,
        max_context_tokens=32768, tokenizer="qwen2", architecture="qwen2",
        quant_files=[Quantization.FP16], quality_tier=QualityTier.GENERAL,
        source=DataSource.VENDORED,
    )
    hw = load_hardware("rtx_3090")  # 24 GiB
    res = evaluate(big, Quantization.FP16, Runtime.VLLM, hw, context_tokens=128)
    assert res.estimate.weights_gib < hw.vram_gb  # weights alone fit
    assert res.estimate.kv_cache_gib < 0.05  # KV is negligible
    assert res.status is FitStatus.DOES_NOT_FIT
    assert res.reason_codes == [ReasonCode.MODEL_WEIGHTS_EXCEED_VRAM]
