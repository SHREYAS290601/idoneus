"""End-to-end feasibility verdicts — the deterministic Evaluation.md §3 cases."""

from idoneus.core.enums import FitStatus, Quantization, ReasonCode, Runtime
from idoneus.core.feasibility.engine import evaluate, evaluate_config
from idoneus.core.hardware.loader import load_hardware
from idoneus.core.metadata.loader import load_model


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
