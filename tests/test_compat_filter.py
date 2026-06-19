"""Compatibility routing and rejection (Evaluation.md §3)."""

import pytest

from idoneus.core.compat.filter import check_compatibility
from idoneus.core.compat.rules import load_rules
from idoneus.core.enums import Quantization, ReasonCode, Runtime
from idoneus.core.hardware.loader import load_hardware
from idoneus.core.metadata.loader import load_model


@pytest.fixture
def model():
    return load_model("qwen2.5-coder-14b")


@pytest.fixture
def gpu():
    return load_hardware("rtx_4090")


def test_awq_routes_to_vllm(model, gpu):
    assert check_compatibility(model, Quantization.AWQ_4BIT, Runtime.VLLM, gpu) == []


def test_gptq_routes_to_vllm(model, gpu):
    assert check_compatibility(model, Quantization.GPTQ_4BIT, Runtime.VLLM, gpu) == []


def test_gguf_routes_to_llama_cpp_and_ollama(model, gpu):
    assert check_compatibility(model, Quantization.GGUF_Q4, Runtime.LLAMA_CPP, gpu) == []
    assert check_compatibility(model, Quantization.GGUF_Q5, Runtime.OLLAMA, gpu) == []


def test_gguf_on_vllm_is_not_compatible(model, gpu):
    # vLLM has no GGUF rule -> routing rejects it.
    reasons = check_compatibility(model, Quantization.GGUF_Q4, Runtime.VLLM, gpu)
    assert ReasonCode.RUNTIME_NOT_COMPATIBLE in reasons


def test_awq_on_llama_cpp_is_not_compatible(model, gpu):
    reasons = check_compatibility(model, Quantization.AWQ_4BIT, Runtime.LLAMA_CPP, gpu)
    assert ReasonCode.RUNTIME_NOT_COMPATIBLE in reasons


def test_gpu_required_absent_when_no_cuda(model):
    from idoneus.core.schemas import HardwareProfile

    cpu_box = HardwareProfile(
        hardware_id="cpu", name="CPU box", vram_gb=1, cuda=False,
        hardware_class="cpu",
    )
    reasons = check_compatibility(model, Quantization.AWQ_4BIT, Runtime.VLLM, cpu_box)
    assert ReasonCode.GPU_REQUIRED_ABSENT in reasons


def test_quantization_unavailable_for_model(gpu):
    from idoneus.core.enums import DataSource, QualityTier
    from idoneus.core.schemas import ModelMetadata

    # A model that only ships GGUF cannot be served as AWQ.
    m = ModelMetadata(
        model_id="gguf-only", family="qwen", params_billion=7, layers=28,
        hidden_size=3584, num_attention_heads=28, num_key_value_heads=4,
        max_context_tokens=32768, tokenizer="qwen2", architecture="qwen2",
        quant_files=[Quantization.GGUF_Q4], quality_tier=QualityTier.GOOD_CODING,
        source=DataSource.VENDORED,
    )
    reasons = check_compatibility(m, Quantization.AWQ_4BIT, Runtime.VLLM, gpu)
    assert ReasonCode.QUANTIZATION_UNAVAILABLE in reasons


def test_table_has_no_sglang():
    runtimes = {r.runtime for r in load_rules()}
    assert runtimes == {Runtime.VLLM, Runtime.LLAMA_CPP, Runtime.OLLAMA}
