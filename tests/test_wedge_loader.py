"""Wedge registry: load, probe matching, and validation."""

import pytest

from idoneus.core.hardware.loader import load_hardware
from idoneus.core.metadata.loader import load_model
from idoneus.core.wedge.loader import (
    load_wedge,
    match_apple_hardware_id,
    match_nvidia_hardware_id,
    validate_wedge,
    wedge_hardware_ids,
    wedge_model_ids,
)


def test_wedge_loads_expected_counts():
    w = load_wedge()
    assert w.version == 1
    assert len(w.hardware) == 69
    assert len(w.models) == 36
    assert "rtx_5070" in wedge_hardware_ids()
    assert "rtx_5090" in wedge_hardware_ids()
    assert "rx_7900_xtx" in wedge_hardware_ids()
    assert "rx_7900_xt" in wedge_hardware_ids()
    assert "arc_b580" in wedge_hardware_ids()
    assert "m3_max_48gb" in wedge_hardware_ids()
    assert "m4_16gb" in wedge_hardware_ids()
    assert "m4_max_128gb" in wedge_hardware_ids()
    assert "codellama-13b-instruct" in wedge_model_ids()
    assert "qwen2.5-coder-1.5b" in wedge_model_ids()
    assert "qwen3-32b" in wedge_model_ids()
    assert "mistral-nemo-instruct-2407" in wedge_model_ids()
    assert "codestral-22b-v0.1" in wedge_model_ids()
    assert "glm-4-9b-chat" in wedge_model_ids()
    assert "codegeex4-all-9b" in wedge_model_ids()
    assert "llama-3.2-3b-instruct" in wedge_model_ids()


def test_match_nvidia_by_name():
    assert match_nvidia_hardware_id("NVIDIA GeForce RTX 4080", 16384) == "rtx_4080"
    assert match_nvidia_hardware_id("NVIDIA GeForce RTX 5090", 32768) == "rtx_5090"
    assert (
        match_nvidia_hardware_id("NVIDIA GeForce RTX 4080 SUPER", 16384)
        == "rtx_4080_super"
    )
    assert match_nvidia_hardware_id("NVIDIA GeForce RTX 3080", 10240) == "rtx_3080_10gb"
    assert match_nvidia_hardware_id("NVIDIA GeForce RTX 3080", 12288) == "rtx_3080_12gb"
    assert (
        match_nvidia_hardware_id("NVIDIA GeForce RTX 4060 Ti", 16384)
        == "rtx_4060_ti_16gb"
    )
    assert (
        match_nvidia_hardware_id("NVIDIA GeForce RTX 4060 Ti", 8192)
        == "rtx_4060_ti_8gb"
    )
    assert match_nvidia_hardware_id("GeForce RTX 4070 Ti SUPER", 16384) == "rtx_4070_ti_super"
    assert match_nvidia_hardware_id("NVIDIA GeForce RTX 5070", 12288) == "rtx_5070"


def test_match_nvidia_refuses_ambiguous_vram_only():
    # 12 GiB and 24 GiB bands are shared by multiple wedge cards — no VRAM-only guess.
    assert match_nvidia_hardware_id("Unknown GPU", 12288) is None
    assert match_nvidia_hardware_id("Unknown GPU", 24576) is None
    assert match_nvidia_hardware_id("Unknown GPU", 16384) is None


def test_match_apple_by_chip_and_unified_memory():
    assert match_apple_hardware_id("Apple M2 Pro", 16.0) == "m2_pro_16gb"
    assert match_apple_hardware_id("Apple M3 Pro", 18.0) == "m3_pro_18gb"
    assert match_apple_hardware_id("Apple M3 Max", 36.0) == "m3_max_36gb"
    assert match_apple_hardware_id("Apple M3 Max", 48.0) == "m3_max_48gb"
    assert match_apple_hardware_id("Apple M4", 16.0) == "m4_16gb"
    assert match_apple_hardware_id("Apple M4 Max", 128.0) == "m4_max_128gb"


def test_match_apple_refuses_unknown_or_ambiguous_profiles():
    assert match_apple_hardware_id("Apple M3 Max", 64.0) is None
    assert match_apple_hardware_id("Apple M4 Pro", 24.0) is None


def test_validate_wedge_is_clean():
    assert validate_wedge() == []


def test_new_hardware_profiles_load():
    for hid in (
        "rtx_4070_ti_super",
        "rtx_4080",
        "rtx_5070",
        "rtx_5090",
        "rtx_4060",
        "rtx_3070",
        "rtx_3080_10gb",
        "rtx_3080_12gb",
        "rtx_3090_ti",
        "rtx_4060_ti_16gb",
        "rtx_4080_super",
        "gtx_1080_ti",
        "rx_7900_xt",
        "rx_7900_xtx",
        "radeon_pro_w7900",
        "arc_b580",
        "arc_a770_16gb",
        "m1_max_64gb",
        "m2_pro_16gb",
        "m2_ultra_192gb",
        "m3_pro_18gb",
        "m3_max_36gb",
        "m3_max_48gb",
        "m4_16gb",
        "m4_max_128gb",
    ):
        hw = load_hardware(hid)
        assert hw is not None
        assert hw.hardware_id == hid


def test_new_models_load_and_route():
    for mid in (
        "llama-3.2-3b-instruct",
        "deepseek-r1-distill-llama-8b",
        "codellama-7b-instruct",
        "codellama-13b-instruct",
        "mistral-7b-instruct-v0.3",
        "qwen2.5-coder-1.5b",
        "qwen2.5-coder-3b",
        "qwen2.5-0.5b-instruct",
        "qwen2.5-32b-instruct",
        "qwen2.5-math-7b-instruct",
        "qwen3-0.6b",
        "qwen3-32b",
        "mistral-nemo-instruct-2407",
        "glm-4-9b-chat",
        "mathstral-7b-v0.1",
        "codestral-22b-v0.1",
        "mistral-small-24b-instruct-2501",
        "glm-4-9b-chat-1m",
        "glm-z1-9b-0414",
        "codegeex4-all-9b",
    ):
        meta = load_model(mid)
        assert meta is not None
        assert meta.quant_files


@pytest.mark.parametrize(
    ("hardware_id", "model_id", "ctx"),
    [
        ("rtx_4080", "llama-3.2-3b-instruct", 16384),
        ("rtx_5070", "qwen2.5-coder-7b", 8192),
        ("rtx_4070_ti_super", "deepseek-r1-distill-llama-8b", 16384),
    ],
)
def test_new_wedge_configs_feasible(hardware_id, model_id, ctx):
    from idoneus.core.enums import Quantization, Runtime
    from idoneus.core.feasibility.engine import evaluate

    hw = load_hardware(hardware_id)
    model = load_model(model_id)
    fit = evaluate(model, Quantization.GGUF_Q4, Runtime.OLLAMA, hw, ctx)
    assert fit.status.value in ("fits", "borderline")
