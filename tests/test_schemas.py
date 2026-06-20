"""Schema validation: provenance wall, cross-field rules, and engine-output guards."""

import pytest
from pydantic import ValidationError

from idoneus.core.enums import (
    ConfidenceLabel,
    DataSource,
    FitStatus,
    QualityTier,
    Quantization,
    ReasonCode,
    Runtime,
)
from idoneus.core.schemas import (
    CompatRule,
    FitResult,
    HardwareProfile,
    MemoryEstimate,
    ModelMetadata,
)


def _meta(**overrides):
    base = dict(
        model_id="qwen2.5-coder-14b",
        family="qwen",
        params_billion=14,
        layers=48,
        hidden_size=5120,
        num_attention_heads=40,
        num_key_value_heads=8,
        max_context_tokens=32768,
        tokenizer="qwen2",
        architecture="qwen2",
        quant_files=[Quantization.FP16, Quantization.AWQ_4BIT],
        quality_tier=QualityTier.STRONG_CODING,
    )
    base.update(overrides)
    return base


def test_vendored_metadata_rejects_revision():
    with pytest.raises(ValidationError):
        ModelMetadata(**_meta(source=DataSource.VENDORED, revision="abc123"))


def test_fetched_metadata_requires_revision():
    with pytest.raises(ValidationError):
        ModelMetadata(**_meta(source=DataSource.FETCHED, revision=None))
    # with a revision it validates
    m = ModelMetadata(**_meta(source=DataSource.FETCHED, revision="abc123"))
    assert m.revision == "abc123"


def test_head_dim_derived():
    m = ModelMetadata(**_meta())
    assert m.head_dim == 128  # 5120 / 40


def test_head_dim_can_use_config_explicit_value():
    m = ModelMetadata(**_meta(hidden_size=2560, num_attention_heads=32,
                              attention_head_dim=128))
    assert m.head_dim == 128


def test_kv_heads_must_divide_attention_heads():
    with pytest.raises(ValidationError):
        ModelMetadata(**_meta(num_key_value_heads=7))


def test_extra_fields_forbidden():
    with pytest.raises(ValidationError):
        ModelMetadata(**_meta(bogus="x"))


def test_hardware_probed_source_allowed_vendored_or_probed():
    HardwareProfile(
        hardware_id="rtx_4090", name="RTX 4090", vram_gb=24, cuda=True,
        hardware_class="consumer_gpu", source=DataSource.PROBED,
    )
    with pytest.raises(ValidationError):
        HardwareProfile(
            hardware_id="x", name="x", vram_gb=24, cuda=True,
            hardware_class="consumer_gpu", source=DataSource.FETCHED,
        )


def test_apple_hardware_uses_unified_memory_not_vram():
    hw = HardwareProfile(
        hardware_id="m3_max_36gb",
        name="Apple M3 Max 36GB",
        unified_memory_gb=36,
        cuda=False,
        hardware_class="apple_silicon",
        source=DataSource.VENDORED,
    )
    assert hw.vram_gb is None
    assert hw.memory_capacity_gib == 36
    assert hw.is_unified_memory


def test_apple_hardware_rejects_fake_vram():
    with pytest.raises(ValidationError):
        HardwareProfile(
            hardware_id="m3_max_36gb",
            name="Apple M3 Max 36GB",
            vram_gb=36,
            unified_memory_gb=36,
            cuda=False,
            hardware_class="apple_silicon",
            source=DataSource.VENDORED,
        )


def test_compat_rule_roundtrip():
    r = CompatRule(
        runtime=Runtime.VLLM, quantization=Quantization.AWQ_4BIT,
        gpu_required=True, cpu_supported=False, notes="GPU serving path",
    )
    assert r.runtime is Runtime.VLLM


def test_fit_result_non_fit_requires_reason():
    with pytest.raises(ValidationError):
        FitResult(status=FitStatus.DOES_NOT_FIT, reason_codes=[])
    # fits needs no reason
    FitResult(status=FitStatus.FITS)
    # non-fit with a reason is fine
    FitResult(
        status=FitStatus.DOES_NOT_FIT,
        reason_codes=[ReasonCode.MODEL_WEIGHTS_EXCEED_VRAM],
    )


def test_confidence_label_independent_of_source():
    # Fetched data source must not imply a measured confidence label.
    assert DataSource.FETCHED.value != ConfidenceLabel.MEASURED.value
    est = MemoryEstimate(
        weights_gib=7.0, kv_cache_gib=1.0, runtime_overhead_gib=2.0,
        activation_gib=0.35, safety_buffer_gib=1.0, point_gib=10.35,
        low_gib=9.3, high_gib=11.4,
    )
    assert est.unit == "GiB"
