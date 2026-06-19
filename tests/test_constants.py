"""Lock test for the pinned feasibility constants.

This test is the contract: a constant cannot change without a deliberate edit here and
an updated cited basis (CLAUDE.md). It exists so no "looks-right" number drifts in.
"""

from idoneus.core.enums import Quantization, Runtime
from idoneus.core.feasibility import constants as c


def test_bytes_per_gib_is_binary():
    assert c.BYTES_PER_GIB == 1073741824  # 2**30, GiB not GB


def test_bytes_per_param_pinned():
    assert c.BYTES_PER_PARAM == {
        Quantization.FP16: 2.0,
        Quantization.INT8: 1.0,
        Quantization.AWQ_4BIT: 0.55,
        Quantization.GPTQ_4BIT: 0.55,
        Quantization.GGUF_Q4: 0.60,
        Quantization.GGUF_Q5: 0.70,
    }


def test_kv_element_is_fp16():
    assert c.KV_BYTES_PER_ELEMENT == 2.0


def test_runtime_overhead_pinned():
    assert c.RUNTIME_OVERHEAD_GIB == {
        Runtime.VLLM: 2.0,
        Runtime.LLAMA_CPP: 0.5,
        Runtime.OLLAMA: 0.6,
    }


def test_modeling_and_buffer_pinned():
    assert c.ACTIVATION_FRACTION == 0.05
    assert c.SAFETY_BUFFER_GIB == 1.0
    assert c.MODELING_ERROR == 0.10


def test_calibration_constants_pinned():
    assert c.CALIBRATED_MODELING_ERROR == 0.05
    assert c.CALIBRATION_LONGCTX_CEILING_TOKENS == 8192
    # A calibrated band must be tighter than an uncalibrated one.
    assert c.CALIBRATED_MODELING_ERROR < c.MODELING_ERROR
    # The long-context ceiling is a real band edge so bucketing stays consistent.
    assert c.CALIBRATION_LONGCTX_CEILING_TOKENS in c.CONTEXT_BANDS


def test_context_bands_pinned():
    assert c.CONTEXT_BANDS == (4096, 8192, 16384, 32768)


def test_context_band_bucketing():
    assert c.context_band(4000) == 4096
    assert c.context_band(4096) == 4096
    assert c.context_band(4097) == 8192
    assert c.context_band(15000) == 16384  # a 15k request reuses the 16k band
    assert c.context_band(32768) == 32768
    assert c.context_band(64000) == 32768  # saturates at the largest band
