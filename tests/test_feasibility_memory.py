"""Memory math: weight values, KV scaling with context, and the +/- band."""

import math

from idoneus.core.enums import Quantization, Runtime
from idoneus.core.feasibility.memory import (
    estimate_total,
    kv_cache_gib,
    weight_memory_gib,
)
from idoneus.core.metadata.loader import load_model


def test_14b_fp16_weights_about_26gib():
    # 14e9 * 2.0 bytes / 2**30 = 26.07 GiB (the classic "14B FP16 ~ 28 GB" in GiB).
    assert math.isclose(weight_memory_gib(14, Quantization.FP16), 26.077, rel_tol=1e-3)


def test_14b_awq_weights_about_7gib():
    assert math.isclose(weight_memory_gib(14, Quantization.AWQ_4BIT), 7.171, rel_tol=1e-3)


def test_kv_cache_grows_with_context():
    model = load_model("qwen2.5-coder-14b")
    kv_4k = kv_cache_gib(model, 4096)
    kv_32k = kv_cache_gib(model, 32768)
    assert kv_32k > kv_4k
    # 8x the context -> 8x the KV cache (linear).
    assert math.isclose(kv_32k, kv_4k * 8, rel_tol=1e-9)


def test_kv_cache_scales_with_batch():
    model = load_model("qwen2.5-coder-14b")
    assert math.isclose(
        kv_cache_gib(model, 4096, batch_size=2),
        kv_cache_gib(model, 4096, batch_size=1) * 2,
        rel_tol=1e-9,
    )


def test_kv_uses_head_dim_and_kv_heads():
    model = load_model("qwen2.5-coder-14b")  # 48 layers, 8 kv heads, head_dim 128
    expected = 2 * 48 * 8 * 128 * 4096 * 1 * 2 / (2**30)
    assert math.isclose(kv_cache_gib(model, 4096), expected, rel_tol=1e-12)


def test_kv_uses_explicit_head_dim_when_config_provides_it():
    model = load_model("qwen3-4b")  # hidden/heads is 80, config head_dim is 128
    expected = 2 * 36 * 8 * 128 * 4096 * 1 * 2 / (2**30)
    assert model.head_dim == 128
    assert math.isclose(kv_cache_gib(model, 4096), expected, rel_tol=1e-12)


def test_estimate_has_band_around_point():
    model = load_model("qwen2.5-coder-14b")
    est = estimate_total(model, Quantization.AWQ_4BIT, Runtime.VLLM, 16384)
    assert est.low_gib < est.point_gib < est.high_gib
    assert math.isclose(est.low_gib, est.point_gib * 0.9, rel_tol=1e-9)
    assert math.isclose(est.high_gib, est.point_gib * 1.1, rel_tol=1e-9)
    # point = weights + kv + runtime_overhead + activation
    assert math.isclose(
        est.point_gib,
        est.weights_gib + est.kv_cache_gib + est.runtime_overhead_gib + est.activation_gib,
        rel_tol=1e-12,
    )


def test_runtime_overhead_differs_by_runtime():
    model = load_model("qwen2.5-coder-14b")
    vllm = estimate_total(model, Quantization.AWQ_4BIT, Runtime.VLLM, 4096)
    # llama.cpp on the same params but GGUF; compare overhead component directly.
    llama = estimate_total(model, Quantization.GGUF_Q4, Runtime.LLAMA_CPP, 4096)
    assert vllm.runtime_overhead_gib == 2.0
    assert llama.runtime_overhead_gib == 0.5
